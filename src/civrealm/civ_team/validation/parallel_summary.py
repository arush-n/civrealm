"""Aggregation helpers for parallel CivTeam benchmark reports."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping


def aggregate_reports(reports: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = [_summary_row(report) for report in reports]
    by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_mode[str(row["mode"])].append(row)
    aggregate: Dict[str, Any] = {}
    for mode, items in sorted(by_mode.items()):
        aggregate[mode] = _mode_summary(items)
    return {
        "type": "parallel_civteam_benchmark_summary",
        "aggregate": aggregate,
        "rows": rows,
    }


def _mode_summary(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    source_totals: Dict[str, float] = {}
    role_totals: Dict[str, float] = {}
    for row in items:
        _add_counts(source_totals, row.get("sources") or {})
        _add_counts(role_totals, row.get("roles") or {})
    return {
        "runs": len(items),
        "ok_runs": sum(1 for row in items if row["ok"]),
        "seeds": [row["seed"] for row in items],
        "mean_city_count": mean(row["own_city_count"] for row in items),
        "mean_unit_count": mean(row["own_unit_count"] for row in items),
        "mean_score": mean(row["score"] for row in items),
        "mean_turn_end": mean(row["turn_end"] for row in items),
        "source_totals": source_totals,
        "role_totals": role_totals,
    }


def _summary_row(report: Mapping[str, Any]) -> Dict[str, Any]:
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    players = last.get("players") if isinstance(last.get("players"), list) else []
    first_player = players[0] if players and isinstance(players[0], Mapping) else {}
    interaction = (
        report.get("interaction_summary")
        if isinstance(report.get("interaction_summary"), Mapping)
        else {}
    )
    return {
        "mode": report.get("mode"),
        "seed": report.get("seed"),
        "ok": bool(report.get("ok")),
        "turn_end": int(report.get("turn_end", 0) or 0),
        "steps": int(report.get("steps", 0) or 0),
        "own_city_count": int(last.get("own_city_count", 0) or 0),
        "own_unit_count": int(last.get("own_unit_count", 0) or 0),
        "score": int(first_player.get("score", 0) or 0),
        "sources": dict(interaction.get("source_totals") or {}),
        "roles": dict(interaction.get("role_totals") or {}),
        "path": report.get("trace_path"),
    }


def _add_counts(target: Dict[str, float], values: Mapping[str, Any]) -> None:
    for key, value in values.items():
        target[str(key)] = target.get(str(key), 0.0) + float(value)
