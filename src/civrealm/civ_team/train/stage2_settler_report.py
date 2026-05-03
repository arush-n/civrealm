"""JSONL and report helpers for Stage-2 settler latency diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional

from civrealm.civ_team.train.stage2_settler_model import RunTimeline


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                yield payload


def merge_report_metrics(timeline: RunTimeline) -> None:
    path = Path(timeline.report)
    if not path.exists():
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(report, Mapping):
        return
    timeline.max_city_count = max(timeline.max_city_count, max_city_count(report))
    if not timeline.third_city_turn:
        timeline.third_city_turn = first_city_turn(report, 3)
    if not timeline.fourth_city_turn:
        timeline.fourth_city_turn = first_city_turn(report, 4)


def record_city_count(row: Mapping[str, Any]) -> int:
    frame = row.get("environment_frame") if isinstance(row.get("environment_frame"), Mapping) else {}
    facts = frame.get("facts") if isinstance(frame.get("facts"), Mapping) else {}
    return safe_int(facts.get("cities"))


def city_food_surplus(row: Mapping[str, Any], city_id: str) -> Optional[float]:
    plan = row.get("city_health_plan") if isinstance(row.get("city_health_plan"), Mapping) else {}
    for item in plan.get("city_reports") or []:
        if not isinstance(item, Mapping):
            continue
        if str(item.get("city_id")) == str(city_id):
            return float_or_none(item.get("food_surplus"))
    return None


def max_city_count(report: Mapping[str, Any]) -> int:
    values = []
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    values.append(safe_int(last.get("own_city_count")))
    for row in report.get("per_turn") or []:
        if isinstance(row, Mapping):
            values.append(safe_int(row.get("own_city_count")))
    return max(values, default=0)


def first_city_turn(report: Mapping[str, Any], threshold: int) -> int:
    for row in report.get("per_turn") or []:
        if isinstance(row, Mapping) and safe_int(row.get("own_city_count")) >= threshold:
            return safe_int(row.get("turn"))
    return 0


def is_settler(actor_context: Mapping[str, Any]) -> bool:
    return "settler" in normalize_action_text(
        actor_context.get("unit_name")
        or actor_context.get("unit_type")
        or actor_context.get("name")
    )


def normalize_action_text(value: Any) -> str:
    return str(value or "").lower().replace("_", " ").replace("-", " ")


def safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def float_or_none(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
