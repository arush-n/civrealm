"""Validation and repair prompts for strategist GoalVector JSON."""
from __future__ import annotations

from typing import Any, Mapping


def contract_problem(data: Any, ctx) -> str:
    if not isinstance(data, Mapping):
        return "response is not a JSON object"
    weights = [_num(data, key) for key in ("expansion", "military", "tech", "diplomacy")]
    total = sum(weights)
    if total <= 1e-9:
        return "goal weights are all zero"
    if not 0.65 <= total <= 1.35:
        return f"goal weights sum to {total:.2f}, not roughly 1"
    visible = set(visible_player_ids(ctx))
    invalid_stance_keys = _invalid_stance_keys(data.get("stance"), visible)
    if invalid_stance_keys:
        return "stance mentions players not visible in this state: " + ",".join(invalid_stance_keys)
    rival = _coerce_int(data.get("primary_rival"))
    if rival is not None and rival not in visible:
        return f"primary_rival {rival} is not visible in this state"
    focus_leaks = _focus_contract_leaks(data)
    if focus_leaks:
        return "tech_focus/build_focus contain agent, advisor, department, or abstract labels: " + ",".join(focus_leaks)
    if len(str(data.get("notes") or "")) > 200:
        return "notes exceeds 200 characters"
    return _threat_problem(data, ctx)


def contract_repair_messages(data: Mapping[str, Any], problem: str, ctx) -> list[dict[str, str]]:
    visible = visible_player_ids(ctx)
    threat = threat_context(ctx)
    visible_text = ", ".join(str(pid) for pid in visible) if visible else "none"
    threat_text = "none" if not threat["threat_ids"] else (
        f"ids={threat['threat_text']}; visible_enemy_units={threat['enemy_units']}; "
        f"military_floor={threat['military_floor']:.2f}"
    )
    return [
        {"role": "system", "content": (
            "Fix strategist JSON contract. Return ONLY one JSON object. "
            "No markdown, no prose outside JSON."
        )},
        {"role": "user", "content": (
            f"Problem: {problem}\n"
            f"Visible foreign player ids: {visible_text}\n"
            f"Threat context: {threat_text}\n"
            f"Previous JSON: {dict(data)}\n"
            "The previous JSON is invalid. Do not copy invalid weights, players, or stances.\n"
            "Rules:\n"
            "- expansion+military+tech+diplomacy must be about 1 and not all zero.\n"
            "- If visible ids are none, use primary_rival:null and stance:{}.\n"
            "- If threat context is not none, set military at least the floor, choose a threat id as primary_rival, and mark it hostile or wary.\n"
            "- tech_focus: Freeciv tech names only, e.g. Pottery, Bronze Working, The Wheel, Currency.\n"
            "- build_focus: Freeciv build names only, e.g. Settlers, Workers, Warriors, Granary.\n"
            "- Do not output advisor/department/executor names.\n"
            "- notes <= 160 chars and must explain the numeric weights.\n"
            f"Use this exact pattern if unsure: {_repair_example(threat)}"
        )},
    ]


def visible_player_ids(ctx) -> list[int]:
    info = ctx.info or {}
    observation = ctx.observation or {}
    my_player_id = _coerce_int(info.get("my_player_id"))
    ids: set[int] = set()
    for section_name in ("others_player", "player", "dipl"):
        for key, value in _mapping_items(observation.get(section_name)):
            player_id = _coerce_int(value.get("player_id", key))
            if player_id is not None and player_id != my_player_id:
                ids.add(player_id)
    for section_name in ("others_unit", "others_city"):
        for value in _mapping_values(observation.get(section_name)):
            player_id = _coerce_int(value.get("owner", value.get("player_id")))
            if player_id is not None and player_id != my_player_id:
                ids.add(player_id)
    return sorted(ids)


def threat_context(ctx) -> dict[str, Any]:
    info = ctx.info or {}
    observation = ctx.observation or {}
    my_player_id = _coerce_int(info.get("my_player_id"))
    threat_ids: set[int] = set()
    enemy_units = 0
    for value in _mapping_values(observation.get("others_unit")):
        owner = _coerce_int(value.get("owner"))
        if owner is not None and owner != my_player_id:
            threat_ids.add(owner)
            enemy_units += 1
    for key, value in _mapping_items(observation.get("others_player")) + _mapping_items(observation.get("dipl")):
        player_id = _coerce_int(value.get("player_id", key))
        state = str(value.get("diplomatic_state", "")).lower()
        if player_id is not None and player_id != my_player_id and ("war" in state or state == "1"):
            threat_ids.add(player_id)
    floor = 0.35 if enemy_units >= 2 else (0.30 if threat_ids else 0.0)
    return {
        "threat_ids": sorted(threat_ids),
        "threat_text": ",".join(str(pid) for pid in sorted(threat_ids)),
        "enemy_units": enemy_units,
        "military_floor": floor,
    }


def _threat_problem(data: Mapping[str, Any], ctx) -> str:
    threat = threat_context(ctx)
    if not threat["threat_ids"]:
        return ""
    military = _num(data, "military")
    rival = _coerce_int(data.get("primary_rival"))
    stance = data.get("stance") if isinstance(data.get("stance"), Mapping) else {}
    if military < threat["military_floor"]:
        return f"visible threat requires military >= {threat['military_floor']:.2f}; got {military:.2f}"
    if rival not in threat["threat_ids"]:
        return "primary_rival must name a visible threat id: " + threat["threat_text"]
    stance_value = stance.get(rival, stance.get(str(rival), ""))
    if str(stance_value).lower() not in {"hostile", "wary"}:
        return f"stance for threat player {rival} must be hostile or wary"
    return ""


def _repair_example(threat: Mapping[str, Any]) -> str:
    ids = list(threat.get("threat_ids") or [])
    if ids:
        rival = ids[0]
        return (
            '{"expansion":0.20,"military":0.45,"tech":0.20,"diplomacy":0.15,'
            f'"primary_rival":{rival},"stance":{{"{rival}":"hostile"}},'
            '"tech_focus":["Bronze Working"],"build_focus":["Warriors"],'
            '"notes":"visible enemy pressure requires defense"}'
        )
    return (
        '{"expansion":0.50,"military":0.15,"tech":0.20,"diplomacy":0.15,'
        '"primary_rival":null,"stance":{},"tech_focus":["Pottery"],'
        '"build_focus":["Settlers"],"notes":"expand from low city count"}'
    )


def _invalid_stance_keys(value: Any, visible: set[int]) -> list[str]:
    if not isinstance(value, Mapping):
        return []
    return sorted(str(key) for key in value if (pid := _coerce_int(key)) is None or pid not in visible)


def _mapping_items(value: Any) -> list[tuple[Any, Mapping[str, Any]]]:
    return [] if not isinstance(value, Mapping) else [
        (key, row) for key, row in value.items() if isinstance(row, Mapping)
    ]


def _mapping_values(value: Any) -> list[Mapping[str, Any]]:
    return [row for _key, row in _mapping_items(value)]


def _focus_contract_leaks(data: Mapping[str, Any]) -> list[str]:
    leaks: list[str] = []
    for field_name in ("tech_focus", "build_focus"):
        values = data.get(field_name)
        if not isinstance(values, list):
            continue
        for value in values:
            text = str(value).strip().lower()
            if text and (text in _NON_FOCUS_LABELS or text.endswith(("_planner", "_executor", "_manager"))):
                leaks.append(f"{field_name}={text}")
    return sorted(set(leaks))


def _num(values: Mapping[str, Any], key: str) -> float:
    try:
        return float(values.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def _coerce_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"", "none", "null", "unknown", "-1"}:
        return None
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


_NON_FOCUS_LABELS = {
    "advisor", "advisors", "agent", "agents", "department", "departments",
    "defense", "diplomacy", "economy", "executor", "executors", "expansion",
    "foreign_affairs", "government", "interior", "military", "operations",
    "science", "strategy", "strategist", "treasury",
}
