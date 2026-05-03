"""Mechanistic validation for CivTeam agent interactions.

This audit is intentionally stricter than unit tests. It asks whether the trace
looks like a hierarchy with grounded execution:

* LLM/advisor commands are visible.
* Executor actions are legal env affordances.
* Roles respect ownership boundaries.
* Tensor actions observe shared command/advisor context.
* The overall action mix covers civilization needs instead of isolated moves.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from civrealm.civ_team.architecture.ownership import ownership_snapshot
from civrealm.civ_team.train.hierarchy import (
    ACTION_CATEGORY_ORDER,
    BrainCommand,
    action_category,
    command_action_alignment,
    command_from_record,
    hierarchy_summary,
    load_hierarchy_records,
    records_to_commanded_examples,
)


@dataclass(frozen=True)
class InteractionAuditThresholds:
    min_legality_rate: float = 1.0
    min_trace_match_rate: float = 1.0
    min_ownership_rate: float = 0.95
    min_tensor_coupling_rate: float = 0.80
    min_required_category_coverage: float = 0.55
    min_command_updates: int = 1


REQUIRED_CIV_CATEGORIES = {
    "settlement",
    "infrastructure",
    "exploration",
    "city_growth",
    "research",
    "economy_policy",
}


def audit_trace_records(
    records: Iterable[Dict[str, Any]],
    thresholds: InteractionAuditThresholds | None = None,
) -> Dict[str, Any]:
    thresholds = thresholds or InteractionAuditThresholds()
    all_records = list(records)
    actions = [r for r in all_records if r.get("type") == "action" and r.get("action")]
    summary = _last_summary(all_records)
    metrics = ((summary.get("snapshot") or {}).get("metrics") or {})
    examples = records_to_commanded_examples(actions)

    legality_rate = _rate(_is_action_legal(record) for record in actions)
    trace_match_rate = _rate(_trace_matches_action(record) for record in actions)
    ownership_rate = _rate(_respects_ownership(record) for record in actions)
    tensor_records = [r for r in actions if r.get("source") == "tensor_policy"]
    tensor_coupling_rate = _rate(_has_tensor_coupling(record) for record in tensor_records)
    categories = [ex.action_category for ex in examples]
    category_counts = _counts(categories)
    required_coverage = (
        len(REQUIRED_CIV_CATEGORIES.intersection(category_counts))
        / max(len(REQUIRED_CIV_CATEGORIES), 1)
    )
    command_updates = int(float(metrics.get("goal_source.llm", 0.0)))
    alignment = [ex.alignment_score for ex in examples]
    counterfactual = counterfactual_command_sensitivity(examples)

    checks = {
        "grounded_legal_actions": legality_rate >= thresholds.min_legality_rate,
        "trace_matches_env_tuple": trace_match_rate >= thresholds.min_trace_match_rate,
        "role_ownership_respected": ownership_rate >= thresholds.min_ownership_rate,
        "tensor_reads_command_context": (
            True if not tensor_records
            else tensor_coupling_rate >= thresholds.min_tensor_coupling_rate
        ),
        "civilization_category_coverage": (
            required_coverage >= thresholds.min_required_category_coverage
        ),
        "llm_brain_updates_visible": command_updates >= thresholds.min_command_updates,
    }
    report = {
        "ok": all(checks.values()),
        "checks": checks,
        "actions": len(actions),
        "metrics": {
            "legality_rate": legality_rate,
            "trace_match_rate": trace_match_rate,
            "ownership_rate": ownership_rate,
            "tensor_coupling_rate": tensor_coupling_rate,
            "required_category_coverage": required_coverage,
            "mean_command_alignment": (
                sum(alignment) / len(alignment) if alignment else 0.0
            ),
            "command_updates": command_updates,
            "counterfactual_command_sensitivity": counterfactual,
        },
        "category_counts": category_counts,
        "hierarchy_summary": hierarchy_summary(actions),
        "failure_examples": _failure_examples(actions),
    }
    return report


def audit_trace_file(path: str | Path,
                     thresholds: InteractionAuditThresholds | None = None
                     ) -> Dict[str, Any]:
    return audit_trace_records(load_hierarchy_records([path]), thresholds)


def counterfactual_command_sensitivity(examples: Sequence[Any]) -> Dict[str, Any]:
    """Measure whether categories respond differently to alternate commands.

    This is not a proof that the policy is optimal. It is a falsification tool:
    if every action category receives the same alignment under every command,
    the command channel is probably decorative.
    """
    if not examples:
        return {"mean_range": 0.0, "examples": 0}
    pure_commands = {
        "expansion": _pure_command("expansion"),
        "military": _pure_command("military"),
        "tech": _pure_command("tech"),
        "diplomacy": _pure_command("diplomacy"),
    }
    ranges = []
    winners: Dict[str, int] = {}
    for ex in examples:
        scores = {
            name: command_action_alignment(command, ex.action_category)
            for name, command in pure_commands.items()
        }
        values = list(scores.values())
        ranges.append(max(values) - min(values))
        winner = max(scores, key=scores.get)
        winners[winner] = winners.get(winner, 0) + 1
    return {
        "examples": len(examples),
        "mean_range": sum(ranges) / len(ranges),
        "max_range": max(ranges),
        "winning_commands": winners,
    }


def _pure_command(name: str) -> BrainCommand:
    goal = {
        "expansion": 0.05,
        "military": 0.05,
        "tech": 0.05,
        "diplomacy": 0.05,
    }
    goal[name] = 0.85
    return BrainCommand(
        turn=0,
        source="counterfactual",
        goal=goal,
        fronts={"max_threat": 0.0, "mean_trust": 0.5},
        strategic_flags={},
        notes=f"pure {name} command",
    )


def _is_action_legal(record: Dict[str, Any]) -> bool:
    action = record.get("action") or {}
    action_name = action.get("action_name")
    legal = record.get("legal_actions")
    return isinstance(legal, list) and action_name in legal


def _trace_matches_action(record: Dict[str, Any]) -> bool:
    action = record.get("action") or {}
    return record.get("action_tuple") == [
        action.get("ctrl_type"),
        action.get("actor_id"),
        action.get("action_name"),
    ]


def _respects_ownership(record: Dict[str, Any]) -> bool:
    role = str(record.get("role") or "")
    action = record.get("action") or {}
    ctrl_type = str(action.get("ctrl_type") or "")
    if role == "utility":
        return True
    spec = ownership_snapshot().get("roles", {}).get(role, {})
    return ctrl_type in set(spec.get("owns_ctrl_types") or [])


def _has_tensor_coupling(record: Dict[str, Any]) -> bool:
    if not record.get("goal"):
        return False
    role = str(record.get("role") or "")
    if role == "governor":
        return bool(record.get("city_plans")) and bool(record.get("subagent_reports"))
    if role == "military":
        return bool(record.get("fronts")) and bool(record.get("subagent_reports"))
    return bool(record.get("subagent_reports"))


def _failure_examples(actions: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    failures = {
        "illegal": [],
        "trace_mismatch": [],
        "ownership": [],
        "tensor_uncoupled": [],
    }
    for record in actions:
        compact = _compact_record(record)
        if not _is_action_legal(record):
            failures["illegal"].append(compact)
        if not _trace_matches_action(record):
            failures["trace_mismatch"].append(compact)
        if not _respects_ownership(record):
            failures["ownership"].append(compact)
        if record.get("source") == "tensor_policy" and not _has_tensor_coupling(record):
            failures["tensor_uncoupled"].append(compact)
    return {k: v[:5] for k, v in failures.items() if v}


def _compact_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "turn": record.get("turn"),
        "role": record.get("role"),
        "source": record.get("source"),
        "action_tuple": record.get("action_tuple"),
        "category": action_category(
            (record.get("action") or {}).get("ctrl_type"),
            (record.get("action") or {}).get("action_name", ""),
        ),
        "reason": record.get("reason"),
    }


def _last_summary(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    for record in reversed(records):
        if record.get("type") == "summary":
            return record
    return {}


def _rate(values: Iterable[bool]) -> float:
    vals = list(values)
    if not vals:
        return 1.0
    return sum(1 for value in vals if value) / len(vals)


def _counts(values: Iterable[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--min-ownership-rate", type=float, default=0.95)
    ap.add_argument("--min-tensor-coupling-rate", type=float, default=0.80)
    args = ap.parse_args()
    report = audit_trace_file(
        args.trace,
        InteractionAuditThresholds(
            min_ownership_rate=args.min_ownership_rate,
            min_tensor_coupling_rate=args.min_tensor_coupling_rate,
        ),
    )
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    if not report["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
