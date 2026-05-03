"""Validate CivTeam interaction traces produced by ``run_team``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from civrealm.civ_team.interaction import DecisionSource


ALLOWED_ACTION_SOURCES = {
    DecisionSource.LLM,
    DecisionSource.TENSOR_POLICY,
    DecisionSource.HEURISTIC,
    DecisionSource.UTILITY,
}


def write_trace_jsonl(path: str,
                      action_records: Iterable[Dict[str, Any]],
                      summary: Optional[Dict[str, Any]] = None) -> None:
    """Write action records plus an optional final summary to JSONL."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for record in action_records:
            fh.write(json.dumps(record, default=str) + "\n")
        if summary is not None:
            fh.write(json.dumps(summary, default=str) + "\n")


def load_trace_jsonl(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSONL: {exc}") from exc
    return records


def validate_trace_records(records: Iterable[Dict[str, Any]],
                           expect_sources: Optional[Iterable[str]] = None,
                           forbid_sources: Optional[Iterable[str]] = None,
                           expect_goal_sources: Optional[Iterable[str]] = None,
                           require_nonempty: bool = True) -> Dict[str, Any]:
    """Validate source attribution, legality, goals, and env tuple shape."""
    all_records = list(records)
    action_records = [r for r in all_records if r.get("type") == "action"]
    summary = _last_summary(all_records)
    errors: List[str] = []

    if require_nonempty and not action_records:
        errors.append("trace has no action records")

    source_counts: Dict[str, int] = {}
    for idx, record in enumerate(action_records):
        source = record.get("source")
        if source not in ALLOWED_ACTION_SOURCES:
            errors.append(f"action[{idx}] has invalid source {source!r}")
        else:
            source_counts[source] = source_counts.get(source, 0) + 1
        _validate_action_record(idx, record, errors)

    metrics = _summary_metrics(summary)
    for source in expect_sources or []:
        if source_counts.get(source, 0) <= 0:
            errors.append(f"expected action source {source!r} was not observed")
    for source in forbid_sources or []:
        if source_counts.get(source, 0) > 0:
            errors.append(f"forbidden action source {source!r} was observed")
    for source in expect_goal_sources or []:
        key = f"goal_source.{source}"
        if float(metrics.get(key, 0.0)) <= 0.0:
            errors.append(f"expected goal source metric {key!r} was not observed")

    result = {
        "actions": len(action_records),
        "source_counts": source_counts,
        "metrics": metrics,
        "errors": errors,
        "ok": not errors,
    }
    if errors:
        raise AssertionError(json.dumps(result, indent=2, default=str))
    return result


def expectations_for_mode(mode: str) -> Dict[str, List[str]]:
    """Return strict source expectations for ``--fail-on-silent-fallback``."""
    normalized = "ollama_full" if mode == "ollama" else mode
    expect_sources: List[str] = []
    forbid_sources: List[str] = []
    expect_goal_sources: List[str] = []

    if normalized == "heuristic":
        forbid_sources.extend([DecisionSource.LLM, DecisionSource.TENSOR_POLICY])
        expect_goal_sources.append(DecisionSource.HEURISTIC)
    if normalized in {
        "ollama_strategist", "ollama_full", "hybrid", "trained",
        "bc_executor", "government_hybrid",
        "government_hybrid_ctde_probe", "government_hybrid_untrained_tensor",
    }:
        expect_goal_sources.append(DecisionSource.LLM)
    if normalized in {
        "nn_governor", "hybrid", "trained", "bc_executor", "government_hybrid",
        "government_hybrid_ctde_probe", "government_hybrid_untrained_tensor",
    }:
        expect_sources.append(DecisionSource.TENSOR_POLICY)
    return {
        "expect_sources": expect_sources,
        "forbid_sources": forbid_sources,
        "expect_goal_sources": expect_goal_sources,
    }


def _validate_action_record(idx: int, record: Dict[str, Any],
                            errors: List[str]) -> None:
    action = record.get("action")
    action_tuple = record.get("action_tuple")
    if not isinstance(action, dict):
        errors.append(f"action[{idx}] missing action object")
        return
    ctrl_type = action.get("ctrl_type")
    actor_id = action.get("actor_id")
    action_name = action.get("action_name")
    if action_tuple != [ctrl_type, actor_id, action_name]:
        errors.append(f"action[{idx}] action_tuple does not match action object")
    legal = record.get("legal_actions")
    if not isinstance(legal, list) or not legal:
        errors.append(f"action[{idx}] missing legal_actions proof")
    elif action_name not in legal:
        errors.append(
            f"action[{idx}] {action_name!r} not present in legal_actions"
        )
    goal = record.get("goal") or {}
    for key in ("expansion", "military", "tech", "diplomacy"):
        if key not in goal:
            errors.append(f"action[{idx}] goal missing {key!r}")


def _last_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    for record in reversed(records):
        if record.get("type") == "summary":
            return record
    return {}


def _summary_metrics(summary: Dict[str, Any]) -> Dict[str, Any]:
    snapshot = summary.get("snapshot") if isinstance(summary, dict) else {}
    if not isinstance(snapshot, dict):
        return {}
    metrics = snapshot.get("metrics") or {}
    return dict(metrics) if isinstance(metrics, dict) else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--expect-source", action="append", default=[])
    ap.add_argument("--forbid-source", action="append", default=[])
    ap.add_argument("--expect-goal-source", action="append", default=[])
    ap.add_argument("--allow-empty", action="store_true")
    args = ap.parse_args()

    result = validate_trace_records(
        load_trace_jsonl(args.trace),
        expect_sources=args.expect_source,
        forbid_sources=args.forbid_source,
        expect_goal_sources=args.expect_goal_source,
        require_nonempty=not args.allow_empty,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
