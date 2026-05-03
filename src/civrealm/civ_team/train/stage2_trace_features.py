"""Stage-2 trace metric and focus labeling helpers."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

from civrealm.civ_team.train.hierarchy import action_category


def stage2_metrics(report: Mapping[str, Any]) -> Dict[str, int]:
    return {
        "max_own_city_count": _max_city_count(report),
        "third_city_turn": _first_city_turn(report, 3),
        "fourth_city_turn": _first_city_turn(report, 4),
        "wonder_count": _wonder_count(report),
        "first_wonder_turn": _first_wonder_turn(report),
    }


def qualifies_stage2(metrics: Mapping[str, int], cfg: Any) -> bool:
    return (
        int(metrics["max_own_city_count"]) >= int(cfg.min_city_count)
        or int(metrics["wonder_count"]) >= int(cfg.min_wonder_count)
    )


def stage_progress(record: Mapping[str, Any], metrics: Mapping[str, int]) -> Dict[str, Any]:
    turn = _int(record.get("turn"))
    fourth = _int(metrics.get("fourth_city_turn"))
    third = _int(metrics.get("third_city_turn"))
    return {
        "turn": turn,
        "third_city_turn": third,
        "fourth_city_turn": fourth,
        "first_wonder_turn": _int(metrics.get("first_wonder_turn")),
        "before_fourth_city": bool(fourth and turn <= fourth),
        "turns_until_fourth_city": (fourth - turn) if fourth and turn else None,
    }


def stage_focus(record: Mapping[str, Any],
                metrics: Mapping[str, int],
                cfg: Any) -> str:
    action = record.get("action") if isinstance(record.get("action"), Mapping) else {}
    ctrl_type = action.get("ctrl_type")
    action_name = str(action.get("action_name") or "")
    category = action_category(ctrl_type, action_name)
    actor = record.get("actor_context") if isinstance(record.get("actor_context"), Mapping) else {}
    turn = _int(record.get("turn"))
    fourth_turn = _int(metrics.get("fourth_city_turn"))
    first_wonder_turn = _int(metrics.get("first_wonder_turn"))
    city_count = record_city_count(record)
    target_floor = _int(actor.get("target_city_floor"))
    before_fourth = bool(fourth_turn and turn <= fourth_turn) or (city_count and city_count < 4)
    near_fourth = bool(
        fourth_turn
        and turn
        and 0 <= fourth_turn - turn <= max(0, int(cfg.focus_window_turns))
    )
    post_fourth = bool(
        (fourth_turn and turn >= fourth_turn)
        or city_count >= 4
        or (first_wonder_turn and turn <= first_wonder_turn)
    )
    if category == "settlement" and (before_fourth or near_fourth or target_floor >= 4):
        return "fourth_city_settlement"
    if category == "city_growth" and (before_fourth or near_fourth or target_floor >= 4):
        return "fourth_city_production"
    if category == "exploration" and before_fourth and _is_settler(actor):
        return "settler_route_to_fourth_city"
    if category == "city_economy" and post_fourth:
        return "post_fourth_wonder_or_compound"
    if category == "infrastructure" and (near_fourth or post_fourth):
        return "support_fourth_city_infrastructure"
    if category in {"defense", "city_military"} and _has_threat(record):
        return "threat_interrupts_stage2_growth"
    return "generic"


def sum_focus_counts(rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for row in rows:
        counts = row.get("focus_counts") if isinstance(row.get("focus_counts"), Mapping) else {}
        for key, value in counts.items():
            out[str(key)] = out.get(str(key), 0) + _int(value)
    return out


def stage_reason(metrics: Mapping[str, int], cfg: Any) -> str:
    reasons = []
    if int(metrics.get("max_own_city_count", 0)) >= int(cfg.min_city_count):
        reasons.append("fourth_city_or_better")
    if int(metrics.get("wonder_count", 0)) >= int(cfg.min_wonder_count):
        reasons.append("first_wonder_or_better")
    return "+".join(reasons) or "stage2_candidate"


def record_city_count(record: Mapping[str, Any]) -> int:
    actor = record.get("actor_context") if isinstance(record.get("actor_context"), Mapping) else {}
    for key in ("city_count", "own_city_count"):
        value = _int(actor.get(key))
        if value:
            return value
    frame = record.get("environment_frame") if isinstance(record.get("environment_frame"), Mapping) else {}
    facts = frame.get("facts") if isinstance(frame.get("facts"), Mapping) else {}
    return _int(facts.get("cities"))


def _max_city_count(report: Mapping[str, Any]) -> int:
    values = []
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    values.append(_int(last.get("own_city_count")))
    for row in report.get("per_turn") or []:
        if isinstance(row, Mapping):
            values.append(_int(row.get("own_city_count")))
    snapshot = report.get("team_snapshot") if isinstance(report.get("team_snapshot"), Mapping) else {}
    snap_last = snapshot.get("last") if isinstance(snapshot.get("last"), Mapping) else {}
    values.append(_int(snap_last.get("own_city_count")))
    return max(values, default=0)


def _wonder_count(report: Mapping[str, Any]) -> int:
    values = []
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    for key in ("wonder_count", "wonders"):
        values.append(_int(last.get(key)))
    score = (
        report.get("game_results", {}).get("score", {})
        if isinstance(report.get("game_results"), Mapping)
        else {}
    )
    if isinstance(score, Mapping):
        values.append(_int(score.get("wonders")))
    for row in report.get("per_turn") or []:
        if isinstance(row, Mapping):
            for key in ("wonder_count", "wonders"):
                values.append(_int(row.get(key)))
    return max(values, default=0)


def _first_wonder_turn(report: Mapping[str, Any]) -> int:
    for row in report.get("per_turn") or []:
        if not isinstance(row, Mapping):
            continue
        if max(_int(row.get("wonder_count")), _int(row.get("wonders"))) > 0:
            return _int(row.get("turn"))
    return _int(report.get("turn_end")) if _wonder_count(report) > 0 else 0


def _first_city_turn(report: Mapping[str, Any], threshold: int) -> int:
    for row in report.get("per_turn") or []:
        if isinstance(row, Mapping) and _int(row.get("own_city_count")) >= threshold:
            return _int(row.get("turn"))
    return 0


def _is_settler(actor: Mapping[str, Any]) -> bool:
    text = _normalize(actor.get("unit_name") or actor.get("unit_type") or actor.get("name"))
    return "settler" in text


def _has_threat(record: Mapping[str, Any]) -> bool:
    fronts = record.get("fronts") if isinstance(record.get("fronts"), Mapping) else {}
    flags = record.get("strategic_flags") if isinstance(record.get("strategic_flags"), Mapping) else {}
    return _int(flags.get("need_defense")) > 0 or _float(fronts.get("max_threat")) > 0.25


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _normalize(value: Any) -> str:
    return str(value or "").lower().replace("_", " ").replace("-", " ")
