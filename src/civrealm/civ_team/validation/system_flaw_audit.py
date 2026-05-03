"""Audit CivTeam traces and context rendering for concrete system flaws."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.llm.context_payload import (
    llm_agent_payload,
    render_llm_agent_payload,
)
from civrealm.civ_team.llm.swarm_runtime import build_swarm_context, render_swarm_context
from civrealm.civ_team.roles.base import RoleContext


def audit_system_flaws(trace_paths: Sequence[str | Path] = ()) -> Dict[str, Any]:
    """Return trace/context flaws that should be fixed or consciously accepted."""
    findings: List[Dict[str, Any]] = []
    context_report = _audit_context_rendering()
    findings.extend(context_report["findings"])
    trace_reports = [_audit_trace(Path(path)) for path in trace_paths]
    for report in trace_reports:
        findings.extend(report["findings"])
    return {
        "kind": "civteam.system_flaw_audit.v1",
        "ok": not any(f["severity"] in {"error", "warning"} for f in findings),
        "context": context_report,
        "traces": trace_reports,
        "findings": findings,
        "summary": _summary(findings),
    }


def _audit_context_rendering() -> Dict[str, Any]:
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(expansion_weight=0.8, tech_weight=0.1)
    ctx = RoleContext(
        observation={"city": {11: {"owner": 0, "size": 3}}},
        info={
            "turn": 1,
            "my_player_id": 0,
            "available_actions": {
                "city": {11: {"produce Settlers": True}},
                "tech": {0: {"research Pottery": True}},
            },
        },
        blackboard=bb,
        already_planned_actors=set(),
    )
    swarm = render_swarm_context(build_swarm_context(ctx, "strategist"), max_chars=3200)
    payload = render_llm_agent_payload(llm_agent_payload(ctx, "strategist"))
    required = ("decision_brief", "legal_affordances", "manual_grounding", "subagent_map")
    findings = []
    for token in required:
        if token not in swarm and token not in payload:
            findings.append(_finding(
                "error", "context.missing_topic", f"missing topic token {token}",
                {"token": token},
            ))
    if "must not emit env actions" not in payload:
        findings.append(_finding("warning", "context.missing_authority",
                                 "strategist prompt lacks explicit no-env-action authority"))
    return {
        "ok": not findings,
        "findings": findings,
        "swarm_chars": len(swarm),
        "payload_chars": len(payload),
    }


def _audit_trace(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {
            "path": str(path),
            "ok": False,
            "records": 0,
            "findings": [_finding("error", "trace.missing", f"{path} not found")],
        }
    raw_data = _load_data(path)
    records = _records_from_data(raw_data)
    source_counts = _count_sources(records)
    if not source_counts and isinstance(raw_data, Mapping):
        source_counts = _source_counts_from_report(raw_data)
    metrics = _last_metrics(records)
    public_rows = [r for r in records if r.get("kind") == "civteam.public_thought.v1"]
    findings = []
    action_total = sum(source_counts.values())
    heuristic = source_counts.get("heuristic", 0) + source_counts.get("utility", 0)
    if action_total and heuristic / action_total > 0.35:
        findings.append(_finding(
            "warning", "trace.high_fallback_share",
            "heuristic/utility actions exceed 35% of selected actions",
            {"heuristic_or_utility": heuristic, "actions": action_total},
        ))
    if action_total and not source_counts.get("tensor_policy"):
        findings.append(_finding(
            "warning", "trace.no_tensor_actions",
            "trace has no tensor_policy actions",
            {"source_counts": source_counts},
        ))
    if public_rows:
        missing = [
            row.get("step") for row in public_rows
            if "goal_grounding_delta" not in _mapping(row.get("evidence"))
        ]
        if missing:
            findings.append(_finding(
                "warning", "public_thought.missing_goal_grounding",
                "public thought rows predate goal-grounding evidence fields",
                {"steps": missing[:12], "count": len(missing)},
            ))
    if _metric(metrics, "fallback.invalid_llm") > 0:
        findings.append(_finding(
            "warning", "trace.invalid_llm_fallback",
            "invalid LLM fallback occurred",
            {"count": _metric(metrics, "fallback.invalid_llm")},
        ))
    if isinstance(raw_data, Mapping):
        findings.extend(_audit_live_outcomes(raw_data, source_counts))
    return {
        "path": str(path),
        "ok": not any(f["severity"] in {"error", "warning"} for f in findings),
        "records": len(records),
        "source_counts": source_counts,
        "findings": findings,
    }


def _load_data(path: Path) -> Any:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    if path.suffix == ".json":
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _records_from_data(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if not isinstance(data, Mapping):
        return []
    if isinstance(data.get("records"), list):
        return [row for row in data["records"] if isinstance(row, dict)]
    trace_path = data.get("trace_path")
    if trace_path:
        path = Path(str(trace_path))
        if path.exists():
            return _records_from_data(_load_data(path))
    return [dict(data)]


def _count_sources(records: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in records:
        source = row.get("source")
        if not source and isinstance(row.get("evidence"), Mapping):
            source = _mapping(row["evidence"].get("selected_action")).get("source")
        if source:
            counts[str(source)] = counts.get(str(source), 0) + 1
    return counts


def _last_metrics(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    for row in reversed(records):
        if isinstance(row.get("snapshot"), Mapping):
            return dict(_mapping(row["snapshot"].get("metrics")))
        if isinstance(row.get("evidence"), Mapping):
            return dict(_mapping(row["evidence"].get("metrics")))
    return {}


def _source_counts_from_report(report: Mapping[str, Any]) -> Dict[str, int]:
    summary = _mapping(report.get("interaction_summary"))
    source_totals = _mapping(summary.get("source_totals"))
    if not source_totals:
        last = _mapping(report.get("last"))
        source_totals = _mapping(last.get("source_counts"))
    out: Dict[str, int] = {}
    for key, value in source_totals.items():
        try:
            out[str(key)] = int(float(value))
        except (TypeError, ValueError):
            continue
    return out


def _audit_live_outcomes(report: Mapping[str, Any],
                         source_counts: Mapping[str, int]) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    turn_end = _int(report.get("turn_end"), _int(_mapping(report.get("last")).get("turn"), 0))
    last = _mapping(report.get("last"))
    own_cities = _int(last.get("own_city_count"), -1)
    if turn_end >= 35 and 0 <= own_cities < 3:
        findings.append(_finding(
            "warning", "outcome.third_city_missed",
            "run reached turn 35+ without a third city",
            {"turn_end": turn_end, "own_city_count": own_cities},
        ))
    best_ai_cities = _best_ai_city_count(report)
    if turn_end >= 30 and best_ai_cities >= 0 and own_cities >= 0 and own_cities + 1 < best_ai_cities:
        findings.append(_finding(
            "warning", "outcome.trailing_ai_city_count",
            "controlled civ city count trails the best AI by more than one city",
            {
                "turn_end": turn_end,
                "own_city_count": own_cities,
                "best_ai_city_count": best_ai_cities,
            },
        ))
    action_total = sum(source_counts.values())
    if action_total and source_counts.get("llm", 0) == 0:
        findings.append(_finding(
            "warning", "trace.no_llm_actions",
            "live report has no LLM-owned env actions",
            {"source_counts": dict(source_counts)},
        ))
    action_summary = _mapping(report.get("action_summary"))
    null_rate = _float(action_summary.get("idle_null_action_rate"), 0.0)
    null_count = _int(action_summary.get("idle_null_actions"), 0)
    if null_count and null_rate > 0.10:
        findings.append(_finding(
            "warning", "trace.high_null_action_rate",
            "model governance left more than 10% of same-turn env steps without an action",
            {
                "null_actions": null_count,
                "null_action_rate": null_rate,
                "steps": action_summary.get("env_steps"),
                "turn_boundary_null_actions": action_summary.get("turn_boundary_null_actions"),
                "sample": action_summary.get("idle_null_action_steps_sample", []),
            },
        ))
    return findings


def _best_ai_city_count(report: Mapping[str, Any]) -> int:
    scorelog = _mapping(report.get("scorelog_summary"))
    players = scorelog.get("players") or []
    values: List[int] = []
    for player in players:
        if not isinstance(player, Mapping):
            continue
        if player.get("is_me"):
            continue
        cities = _mapping(player.get("cities"))
        value = _int(cities.get("last"), -1)
        if value >= 0:
            values.append(value)
    return max(values, default=-1)


def _summary(findings: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for finding in findings:
        sev = str(finding.get("severity", "unknown"))
        out[sev] = out.get(sev, 0) + 1
    return out


def _finding(severity: str, code: str, message: str,
             evidence: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    return {
        "severity": severity,
        "code": code,
        "message": message,
        "evidence": dict(evidence or {}),
    }


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _metric(metrics: Mapping[str, Any], key: str) -> float:
    try:
        return float(metrics.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", action="append", default=[])
    parser.add_argument("--out", default="traces/diagnostics/system_flaw_audit.json")
    args = parser.parse_args()
    report = audit_system_flaws(args.trace)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
