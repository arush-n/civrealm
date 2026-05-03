"""Local repair helpers for strategist GoalVector JSON."""
from __future__ import annotations

from typing import Any, Mapping

from civrealm.civ_team.llm.goal_contract import (
    _NON_FOCUS_LABELS,
    _coerce_int,
    _num,
    contract_problem,
    threat_context,
    visible_player_ids,
)


def local_contract_repair(data: Any, ctx) -> dict[str, Any] | None:
    if not isinstance(data, Mapping):
        return None
    repaired: dict[str, Any] = dict(data)
    visible = set(visible_player_ids(ctx))
    threat = threat_context(ctx)
    if not _repair_weights(repaired):
        return None
    _repair_stance_and_rival(repaired, visible, threat)
    _repair_focus(repaired)
    notes = str(repaired.get("notes") or "")
    if len(notes) > 200:
        repaired["notes"] = notes[:200]
    return None if contract_problem(repaired, ctx) else repaired


def _repair_weights(repaired: dict[str, Any]) -> bool:
    keys = ("expansion", "military", "tech", "diplomacy")
    weights = {key: _num(repaired, key) for key in keys}
    total = sum(weights.values())
    if total <= 1e-9:
        return False
    if not 0.65 <= total <= 1.35:
        for key, value in weights.items():
            repaired[key] = max(0.0, min(1.0, value / total))
    return True


def _repair_stance_and_rival(repaired: dict[str, Any],
                             visible: set[int],
                             threat: Mapping[str, Any]) -> None:
    stance = repaired.get("stance")
    repaired["stance"] = {
        int(key): str(value)
        for key, value in stance.items()
        if isinstance(stance, Mapping)
        and (pid := _coerce_int(key)) is not None
        and pid in visible
    }
    rival = _coerce_int(repaired.get("primary_rival"))
    if rival is not None and rival not in visible:
        repaired["primary_rival"] = None
    if threat["threat_ids"]:
        _repair_threat_stance(repaired, threat)


def _repair_threat_stance(repaired: dict[str, Any],
                          threat: Mapping[str, Any]) -> None:
    military_floor = max(0.0, min(1.0, float(threat["military_floor"])))
    if _num(repaired, "military") < military_floor:
        repaired["military"] = military_floor
    rival = _coerce_int(repaired.get("primary_rival"))
    if rival not in threat["threat_ids"]:
        repaired["primary_rival"] = threat["threat_ids"][0]
        rival = threat["threat_ids"][0]
    stance = repaired.get("stance") if isinstance(repaired.get("stance"), dict) else {}
    if str(stance.get(rival, stance.get(str(rival), ""))).lower() not in {"hostile", "wary"}:
        stance[rival] = "hostile"
    repaired["stance"] = stance
    weights = {
        key: _num(repaired, key)
        for key in ("expansion", "military", "tech", "diplomacy")
    }
    other_keys = ("expansion", "tech", "diplomacy")
    other_total = sum(max(0.0, weights[key]) for key in other_keys)
    remaining = max(0.0, 1.0 - military_floor)
    repaired["military"] = military_floor
    if other_total <= 1e-9:
        share = remaining / len(other_keys)
        for key in other_keys:
            repaired[key] = share
    else:
        for key in other_keys:
            repaired[key] = max(0.0, weights[key]) / other_total * remaining


def _repair_focus(repaired: dict[str, Any]) -> None:
    for field_name in ("tech_focus", "build_focus"):
        values = repaired.get(field_name)
        if not isinstance(values, list):
            continue
        repaired[field_name] = [
            text for value in values
            if (text := str(value).strip())
            and text.lower() not in _NON_FOCUS_LABELS
            and not text.lower().endswith(("_planner", "_executor", "_manager"))
        ]
