"""Delegation trace extraction and low-compute routing policy training.

The delegation boundary has two coupled responsibilities:

- convert action traces into agent-local `delegate` vs `process_self` examples;
- train a tiny linear classifier that can replace static routing thresholds.

Keeping these together avoids a split where the policy silently drifts away from
the trace schema it consumes.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


DELEGATION_FEATURE_NAMES = (
    "bias",
    "pressure.expansion",
    "pressure.defense",
    "pressure.science",
    "pressure.diplomacy",
    "pressure.development",
    "has_unit_ctrl",
    "has_city_ctrl",
    "has_tech_ctrl",
    "has_dipl_ctrl",
    "phase.founding",
    "phase.crisis_defense",
    "phase.expansion_race",
    "agent.contexts_seen_log",
    "agent.actions_selected_log",
    "agent.has_prior_action",
)


def build_delegation_examples(records: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Extract delegation examples from action traces."""

    examples: List[Dict[str, Any]] = []
    for record in records:
        if record.get("type") == "action":
            example = _example_from_trace_action(record)
            if example is not None:
                examples.append(example)
        elif record.get("type") == "summary":
            examples.extend(_examples_from_summary(record))
    return examples


def delegation_summary(examples: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = list(examples)
    return {
        "examples": len(rows),
        "modes": _counts(row.get("mode") for row in rows),
        "roles": _counts(row.get("role") for row in rows),
        "phases": _counts(row.get("phase") for row in rows),
        "called_subagents": _counts(
            subagent
            for row in rows
            for subagent in (row.get("selected_subagents") or [])
        ),
    }


def load_trace_records(paths: Iterable[str | Path]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            records.extend(json.loads(line) for line in handle if line.strip())
    return records


def _example_from_trace_action(record: Mapping[str, Any]) -> Dict[str, Any] | None:
    delegation = dict(record.get("government_delegation") or {})
    context = dict(record.get("government_context") or {})
    agent_state = dict(record.get("agent_state") or {})
    if not delegation and not context:
        return None
    return _example_from_parts(
        turn=record.get("turn"),
        role=record.get("role"),
        source=record.get("source"),
        delegation=delegation,
        context=context,
        agent_state=agent_state,
        action=dict(record.get("action") or {}),
        score=float(record.get("score", 0.0) or 0.0),
        urgency=float(record.get("urgency", 0.0) or 0.0),
        outcome_proxy=_outcome_proxy(record),
    )


def _examples_from_summary(record: Mapping[str, Any]) -> List[Dict[str, Any]]:
    snapshot = record.get("snapshot") if isinstance(record.get("snapshot"), Mapping) else {}
    delegations = snapshot.get("government_delegations") if isinstance(snapshot.get("government_delegations"), Mapping) else {}
    if not delegations:
        return []
    agent_states = _agent_state_by_name(snapshot)
    examples: List[Dict[str, Any]] = []
    for role, delegation in delegations.items():
        if not isinstance(delegation, Mapping):
            continue
        agent_state = agent_states.get(str(role), {})
        examples.append(_example_from_parts(
            turn=delegation.get("turn") or snapshot.get("turn") or record.get("turn"),
            role=str(role),
            source="summary",
            delegation=dict(delegation),
            context={},
            agent_state=agent_state,
            action={},
            score=0.0,
            urgency=0.0,
            outcome_proxy=_outcome_proxy(record),
        ))
    return examples


def _example_from_parts(*,
                        turn: Any,
                        role: Any,
                        source: Any,
                        delegation: Mapping[str, Any],
                        context: Mapping[str, Any],
                        agent_state: Mapping[str, Any],
                        action: Mapping[str, Any],
                        score: float,
                        urgency: float,
                        outcome_proxy: Mapping[str, Any]) -> Dict[str, Any]:
    state_used = delegation.get("state_used") if isinstance(delegation.get("state_used"), Mapping) else {}
    legal = context.get("legal_action_summary") if isinstance(context.get("legal_action_summary"), Mapping) else {}
    return {
        "turn": turn,
        "role": role,
        "source": source,
        "mode": delegation.get("mode", "unknown"),
        "selected_subagents": list(delegation.get("selected_subagents") or []),
        "rejected_subagents": list(delegation.get("rejected_subagents") or []),
        "phase": (
            delegation.get("phase")
            or (context.get("environment") or {}).get("phase")
            or "unknown"
        ),
        "departments": list(context.get("departments") or state_used.get("departments") or []),
        "pressures": dict(context.get("pressures") or state_used.get("pressures") or {}),
        "legal_ctrl_types": list(legal.get("ctrl_types") or state_used.get("legal_ctrl_types") or []),
        "agent_counters": dict(agent_state.get("counters") or {}),
        "action": dict(action or {}),
        "score": score,
        "urgency": urgency,
        "policy": delegation.get("policy"),
        "policy_score": delegation.get("policy_score"),
        "outcome_proxy": dict(outcome_proxy),
    }


def _agent_state_by_name(snapshot: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    agent_state = snapshot.get("agent_states") if isinstance(snapshot.get("agent_states"), Mapping) else {}
    rows = agent_state.get("states") if isinstance(agent_state.get("states"), list) else []
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if isinstance(row, Mapping) and row.get("name") is not None:
            out[str(row.get("name"))] = dict(row)
    return out


@dataclass
class LinearDelegationPolicy:
    """Serializable linear delegate/process_self classifier."""

    weights: Dict[str, float] = field(default_factory=dict)
    threshold: float = 0.0

    def score(self, example: Mapping[str, Any]) -> float:
        features = delegation_features(example)
        return sum(self.weights.get(name, 0.0) * value for name, value in features.items())

    def predict_mode(self, example: Mapping[str, Any]) -> str:
        return "delegate" if self.score(example) >= self.threshold else "process_self"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "civteam.linear_delegation_policy.v1",
            "feature_names": list(DELEGATION_FEATURE_NAMES),
            "weights": dict(self.weights),
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LinearDelegationPolicy":
        return cls(
            weights={str(k): float(v) for k, v in dict(data.get("weights") or {}).items()},
            threshold=float(data.get("threshold", 0.0)),
        )


def delegation_features(example: Mapping[str, Any]) -> Dict[str, float]:
    pressures = example.get("pressures") if isinstance(example.get("pressures"), Mapping) else {}
    ctrl_types = {str(x) for x in (example.get("legal_ctrl_types") or [])}
    counters = example.get("agent_counters") if isinstance(example.get("agent_counters"), Mapping) else {}
    phase = str(example.get("phase") or "")
    return {
        "bias": 1.0,
        "pressure.expansion": _num(pressures, "expansion"),
        "pressure.defense": _num(pressures, "defense"),
        "pressure.science": _num(pressures, "science"),
        "pressure.diplomacy": _num(pressures, "diplomacy"),
        "pressure.development": _num(pressures, "development"),
        "has_unit_ctrl": 1.0 if "unit" in ctrl_types else 0.0,
        "has_city_ctrl": 1.0 if "city" in ctrl_types else 0.0,
        "has_tech_ctrl": 1.0 if "tech" in ctrl_types else 0.0,
        "has_dipl_ctrl": 1.0 if "dipl" in ctrl_types or "player" in ctrl_types else 0.0,
        "phase.founding": 1.0 if phase == "founding" else 0.0,
        "phase.crisis_defense": 1.0 if phase == "crisis_defense" else 0.0,
        "phase.expansion_race": 1.0 if phase == "expansion_race" else 0.0,
        "agent.contexts_seen_log": math.log1p(_num(counters, "contexts_seen")),
        "agent.actions_selected_log": math.log1p(_num(counters, "actions_selected")),
        "agent.has_prior_action": 1.0 if _num(counters, "actions_selected") > 0 else 0.0,
    }


def train_linear_delegation_policy(examples: Sequence[Mapping[str, Any]],
                                   *,
                                   epochs: int = 20,
                                   lr: float = 0.2) -> Dict[str, Any]:
    """Train a perceptron-style delegate classifier."""

    rows = [dict(row) for row in examples if str(row.get("mode")) in {"delegate", "process_self"}]
    if not rows:
        return {
            "examples": 0,
            "policy": LinearDelegationPolicy().to_dict(),
            "metrics": {"accuracy": 0.0},
            "summary": {},
        }
    policy = LinearDelegationPolicy(weights={name: 0.0 for name in DELEGATION_FEATURE_NAMES})
    for _ in range(max(1, int(epochs))):
        for row in rows:
            y = 1.0 if row.get("mode") == "delegate" else -1.0
            score = policy.score(row)
            if y * score <= 0.0:
                features = delegation_features(row)
                for name, value in features.items():
                    policy.weights[name] = policy.weights.get(name, 0.0) + lr * y * value
    metrics = evaluate_delegation_policy(policy, rows)
    return {
        "examples": len(rows),
        "policy": policy.to_dict(),
        "metrics": metrics,
        "summary": delegation_summary(rows),
    }


def evaluate_delegation_policy(policy: LinearDelegationPolicy,
                               examples: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = [dict(row) for row in examples if str(row.get("mode")) in {"delegate", "process_self"}]
    if not rows:
        return {"accuracy": 0.0, "examples": 0, "confusion": {}}
    confusion: Dict[str, int] = {}
    correct = 0
    for row in rows:
        truth = str(row.get("mode"))
        pred = policy.predict_mode(row)
        correct += int(pred == truth)
        key = f"{truth}->{pred}"
        confusion[key] = confusion.get(key, 0) + 1
    return {
        "accuracy": correct / len(rows),
        "examples": len(rows),
        "confusion": confusion,
    }


def _num(values: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(values.get(key, default))
    except (TypeError, ValueError):
        return default


def _outcome_proxy(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "selected_score": float(record.get("score", 0.0) or 0.0),
        "urgency": float(record.get("urgency", 0.0) or 0.0),
        "source": record.get("source"),
        "is_tensor": record.get("source") == "tensor_policy",
        "is_heuristic": record.get("source") == "heuristic",
    }


def _counts(values: Iterable[Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for value in values:
        key = str(value)
        out[key] = out.get(key, 0) + 1
    return out


def _load_examples(paths: Iterable[str | Path], from_trace: bool) -> List[Dict[str, Any]]:
    if from_trace:
        return build_delegation_examples(load_trace_records(paths))
    rows: List[Dict[str, Any]] = []
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--from-trace", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.2)
    parser.add_argument("--out", default="ckpts/civ_team/delegation_policy.json")
    parser.add_argument("--report-out", default="traces/training/delegation_policy_report.json")
    args = parser.parse_args()
    examples = _load_examples(args.input, args.from_trace)
    report = train_linear_delegation_policy(examples, epochs=args.epochs, lr=args.lr)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report["policy"], indent=2, sort_keys=True), encoding="utf-8")
    report_out = Path(args.report_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "policy"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
