"""Natural-language public thought logs for live CivTeam runs.

These records are not raw model chain-of-thought. They are auditable summaries
derived from blackboard state, LLM outputs, delegation records, and env actions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


class PublicThoughtLogWriter:
    """Append-only JSONL writer for public orchestrator thought summaries."""

    def __init__(self, path: Optional[str] = None, *, print_thoughts: bool = False):
        self.path = Path(path) if path else None
        self.print_thoughts = bool(print_thoughts)
        self._previous_metrics: Dict[str, float] = {}
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")

    def write_step(self, *,
                   step: int,
                   observation: Any,
                   info: Mapping[str, Any],
                   action: Any,
                   reward: float,
                   snapshot: Mapping[str, Any],
                   growth_record: Optional[Mapping[str, Any]] = None
                   ) -> Dict[str, Any]:
        record = build_public_thought_record(
            step=step,
            observation=observation,
            info=info,
            action=action,
            reward=reward,
            snapshot=snapshot,
            growth_record=growth_record,
            previous_metrics=self._previous_metrics,
        )
        self._previous_metrics = _float_metrics(snapshot.get("metrics") or {})
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
        if self.print_thoughts:
            print(record["public_thought"], flush=True)
        return record


class LLMOnlyLogWriter:
    """Append model-generated public outputs without env/action summaries."""

    def __init__(self, path: Optional[str] = None):
        self.path = Path(path) if path else None
        self._seen: set[str] = set()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")

    def write_step(self, *, snapshot: Mapping[str, Any]) -> list[Dict[str, Any]]:
        if self.path is None:
            return []
        rows = []
        for output in snapshot.get("llm_outputs") or []:
            if not isinstance(output, Mapping):
                continue
            text = " ".join(str(output.get("text") or "").split())
            if not text:
                continue
            key = f"{output.get('turn')}|{output.get('agent')}|{text}"
            if key in self._seen:
                continue
            self._seen.add(key)
            rows.append({
                "turn": output.get("turn"),
                "agent": output.get("agent"),
                "text": text,
            })
        if rows:
            with self.path.open("a", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, default=str) + "\n")
        return rows


def build_public_thought_record(*,
                                step: int,
                                observation: Any,
                                info: Mapping[str, Any],
                                action: Any,
                                reward: float,
                                snapshot: Mapping[str, Any],
                                growth_record: Optional[Mapping[str, Any]] = None,
                                previous_metrics: Optional[Mapping[str, Any]] = None
                                ) -> Dict[str, Any]:
    """Build one natural-language row explaining the public decision state."""
    del observation
    metrics = _float_metrics(snapshot.get("metrics") or {})
    deltas = _metric_delta(metrics, previous_metrics or {})
    trace = _last(snapshot.get("trace") or [])
    goal = snapshot.get("goals") or {}
    env = snapshot.get("environment_frame") or {}
    gov = snapshot.get("government_plan") or {}
    delegations = snapshot.get("government_delegations") or {}
    memory = snapshot.get("memory") or {}
    growth = dict(growth_record or {})
    turn = _safe_int(info.get("turn", snapshot.get("turn", 0)), 0)
    selected = _selected_action(trace, action)
    llm_delta = {
        key.replace("llm.call.", ""): value
        for key, value in deltas.items()
        if key.startswith("llm.call.")
    }
    source_delta = {
        key.replace("source_action.", ""): value
        for key, value in deltas.items()
        if key.startswith("source_action.")
    }
    grounding_delta = {
        key.replace("goal_grounding.", ""): value
        for key, value in deltas.items()
        if key.startswith("goal_grounding.")
    }
    memory_records = list(memory.get("records") or [])
    memory_namespaces = sorted({
        str(row.get("namespace"))
        for row in memory_records
        if isinstance(row, Mapping) and row.get("namespace")
    })
    sentences = [
        f"Turn {turn}, step {step}: the public orchestrator reviewed {env.get('summary', 'the current environment')}.",
        _goal_sentence(goal),
        _government_sentence(gov),
        _delegation_sentence(delegations),
        _llm_sentence(llm_delta),
        _grounding_sentence(grounding_delta),
        _action_sentence(selected, source_delta),
        _growth_sentence(growth),
        _memory_sentence(memory_records, memory_namespaces),
    ]
    text = " ".join(sentence for sentence in sentences if sentence)
    return {
        "type": "public_thought",
        "kind": "civteam.public_thought.v1",
        "step": int(step),
        "turn": turn,
        "chain_of_thought_exposed": False,
        "public_thought": text,
        "evidence": {
            "phase": env.get("phase"),
            "agenda": gov.get("agenda"),
            "doctrine": gov.get("doctrine"),
            "goal": _goal_weights(goal),
            "llm_call_delta": llm_delta,
            "goal_grounding_delta": grounding_delta,
            "source_action_delta": source_delta,
            "selected_action": selected,
            "delegations": {
                name: {
                    "mode": row.get("mode"),
                    "selected_subagents": list(row.get("selected_subagents") or []),
                    "policy": row.get("policy"),
                }
                for name, row in delegations.items()
                if isinstance(row, Mapping)
            },
            "growth": _growth_evidence(growth),
            "memory": {
                "record_count": len(memory_records),
                "namespaces": memory_namespaces[:12],
            },
            "reward": _json_number(reward),
        },
    }


def _selected_action(trace: Mapping[str, Any], action: Any) -> Dict[str, Any]:
    if isinstance(trace, Mapping):
        env_action = trace.get("action") or {}
        return {
            "role": trace.get("role"),
            "source": trace.get("source"),
            "ctrl_type": env_action.get("ctrl_type"),
            "actor_id": env_action.get("actor_id"),
            "action_name": env_action.get("action_name"),
            "reason": trace.get("reason"),
        }
    if action is None:
        return {}
    try:
        ctrl_type, actor_id, action_name = action
        return {"ctrl_type": ctrl_type, "actor_id": actor_id, "action_name": action_name}
    except Exception:
        return {"action": str(action)}


def _goal_sentence(goal: Mapping[str, Any]) -> str:
    weights = _goal_weights(goal)
    if not weights:
        return ""
    return (
        "The active goal weights were "
        f"expansion={weights.get('expansion'):.2f}, "
        f"military={weights.get('military'):.2f}, "
        f"tech={weights.get('tech'):.2f}, "
        f"diplomacy={weights.get('diplomacy'):.2f}."
    )


def _government_sentence(plan: Mapping[str, Any]) -> str:
    if not plan:
        return "The government plan was not yet available."
    return (
        f"The leader agenda was {plan.get('agenda')} under "
        f"{plan.get('doctrine')} doctrine."
    )


def _delegation_sentence(delegations: Mapping[str, Any]) -> str:
    selected = []
    for agent, row in delegations.items():
        if isinstance(row, Mapping) and row.get("selected_subagents"):
            selected.append(f"{agent}->{','.join(row.get('selected_subagents') or [])}")
    if not selected:
        return "No LLM subagent delegation was selected for this step."
    return "Delegation selected " + "; ".join(selected[:4]) + "."


def _llm_sentence(llm_delta: Mapping[str, float]) -> str:
    calls = {k: v for k, v in llm_delta.items() if v > 0}
    if not calls:
        return "No new LLM call was recorded on this decision surface."
    return "New LLM calls were " + ", ".join(f"{k}={v:.0f}" for k, v in sorted(calls.items())) + "."


def _grounding_sentence(grounding_delta: Mapping[str, float]) -> str:
    reasons = [
        key for key, value in sorted(grounding_delta.items())
        if key != "adjusted" and value > 0
    ]
    if not grounding_delta.get("adjusted"):
        return "No LLM goal-grounding correction was needed."
    if not reasons:
        return "The LLM goal was grounded against executable Freeciv state."
    return (
        "The LLM goal was grounded for gameplay because "
        + ", ".join(reasons[:4])
        + "."
    )


def _action_sentence(selected: Mapping[str, Any],
                     source_delta: Mapping[str, float]) -> str:
    if not selected:
        return "No environment action was selected."
    source = selected.get("source") or "unknown"
    role = selected.get("role") or "unknown"
    action = selected.get("action_name") or selected.get("action")
    totals = ", ".join(f"{k}={v:.0f}" for k, v in sorted(source_delta.items()) if v > 0)
    suffix = f" Source deltas: {totals}." if totals else ""
    return f"The selected action was {role}[{source}] -> {action}.{suffix}"


def _growth_sentence(growth: Mapping[str, Any]) -> str:
    if not growth:
        return ""
    return (
        f"Observed growth state: own cities={growth.get('own_city_count')}, "
        f"own units={growth.get('own_unit_count')}, "
        f"known AI civs={growth.get('ai_count')}."
    )


def _memory_sentence(records: list, namespaces: list) -> str:
    if not records:
        return "No memory records were visible in the public snapshot."
    return (
        f"Memory snapshot contained {len(records)} records across "
        f"{len(namespaces)} namespaces."
    )


def _goal_weights(goal: Mapping[str, Any]) -> Dict[str, float]:
    out = {}
    for key in ("expansion", "military", "tech", "diplomacy"):
        if key in goal:
            out[key] = _float(goal.get(key), 0.0)
    return out


def _growth_evidence(growth: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        key: growth.get(key)
        for key in ("own_city_count", "own_unit_count", "ai_count", "player_count")
        if key in growth
    }


def _metric_delta(current: Mapping[str, float],
                  previous: Mapping[str, Any]) -> Dict[str, float]:
    prior = _float_metrics(previous)
    return {
        key: value - prior.get(key, 0.0)
        for key, value in current.items()
        if value - prior.get(key, 0.0)
    }


def _float_metrics(metrics: Mapping[str, Any]) -> Dict[str, float]:
    return {str(k): _float(v, 0.0) for k, v in (metrics or {}).items()}


def _last(values: Any) -> Any:
    return values[-1] if isinstance(values, list) and values else {}


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _json_number(value: Any) -> Any:
    try:
        return float(value)
    except (TypeError, ValueError):
        return value
