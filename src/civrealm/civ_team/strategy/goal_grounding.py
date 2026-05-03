"""Ground LLM GoalVectors into executable, gameplay-safe Freeciv priorities."""
from __future__ import annotations

from typing import Any, Iterable, List, MutableMapping

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.strategy.early_game import (
    EARLY_GAME_MAX_TURN,
    extract_early_game_state,
)


CORE_TECHS = (
    "Pottery", "Bronze Working", "The Wheel", "Currency", "Writing",
    "Map Making", "Warrior Code", "Alphabet", "Masonry", "Horseback Riding",
    "Literacy", "Trade",
)
CORE_BUILDS = (
    "Settlers", "Workers", "Granary", "Warriors", "Barracks", "City Walls",
    "Library", "Marketplace", "Phalanx", "Temple",
)
ABSTRACT_FOCUS_TERMS = {
    "legal_treaty", "peacekeeping", "territory", "trade", "growth",
    "economy", "science", "military", "diplomacy",
}


def ground_goal_for_gameplay(goal: GoalVector, ctx: Any) -> GoalVector:
    """Return a GoalVector adjusted for the current executable Freeciv state."""
    state = extract_early_game_state(ctx.info or {}, ctx.observation, ctx.blackboard)
    available = (ctx.info or {}).get("available_actions") or {}
    can_diplomacy = bool((available.get("dipl") or {}) or (available.get("player") or {}))
    g = goal.normalized()
    reasons: List[str] = []

    weights = {
        "expansion": g.expansion_weight,
        "military": g.military_weight,
        "tech": g.tech_weight,
        "diplomacy": g.diplomacy_weight,
    }

    if state.turn <= EARLY_GAME_MAX_TURN:
        if state.max_threat >= 0.55 or state.enemy_units > state.units:
            _raise_weight(weights, "military", 0.48)
            _cap_weight(weights, "expansion", 0.24)
            reasons.append("threat_prioritizes_defense")
        elif state.cities < 3 or state.has_settler_action:
            floor = 0.50 if state.has_settler_action or state.cities == 0 else 0.42
            _raise_weight(weights, "expansion", floor)
            _cap_weight(weights, "diplomacy", 0.22)
            reasons.append("early_city_count_prioritizes_expansion")

    if not can_diplomacy and weights["diplomacy"] > 0.22:
        _cap_weight(weights, "diplomacy", 0.22)
        reasons.append("no_diplomacy_surface_caps_diplomacy")

    tech_focus = _ground_focus(g.tech_focus, CORE_TECHS)
    build_focus = _ground_focus(g.build_focus, CORE_BUILDS)
    if len(tech_focus) < len([x for x in g.tech_focus if x]):
        reasons.append("filtered_abstract_tech_focus")
    if len(build_focus) < len([x for x in g.build_focus if x]):
        reasons.append("filtered_abstract_build_focus")

    if not tech_focus:
        tech_focus = _default_tech_focus(state)
        reasons.append("defaulted_tech_focus")
    if not build_focus:
        build_focus = _default_build_focus(state)
        reasons.append("defaulted_build_focus")
    if state.max_threat >= 0.55 or state.enemy_units > state.units:
        tech_focus = _merge_focus(_default_tech_focus(state), tech_focus)
        build_focus = _merge_focus(_default_build_focus(state), build_focus)

    normalized = _normalize_weights(weights)
    if not can_diplomacy and normalized["diplomacy"] > 0.22:
        excess = normalized["diplomacy"] - 0.22
        normalized["diplomacy"] = 0.22
        target = "military" if state.max_threat >= 0.55 else "expansion"
        normalized[target] += excess
        normalized = _normalize_weights(normalized)
    grounded = GoalVector(
        expansion_weight=normalized["expansion"],
        military_weight=normalized["military"],
        tech_weight=normalized["tech"],
        diplomacy_weight=normalized["diplomacy"],
        primary_rival_player_id=g.primary_rival_player_id,
        tech_focus=tech_focus,
        build_focus=build_focus,
        stance=dict(g.stance),
        notes=_grounded_notes(g.notes, reasons),
    ).normalized()
    _record_grounding(ctx.blackboard, g, grounded, reasons)
    return grounded


def _raise_weight(weights: MutableMapping[str, float],
                  key: str,
                  minimum: float) -> None:
    if weights[key] < minimum:
        weights[key] = minimum


def _cap_weight(weights: MutableMapping[str, float],
                key: str,
                maximum: float) -> None:
    if weights[key] > maximum:
        weights[key] = maximum


def _normalize_weights(weights: MutableMapping[str, float]) -> dict:
    total = sum(max(0.0, float(v)) for v in weights.values()) or 1.0
    return {key: max(0.0, float(value)) / total for key, value in weights.items()}


def _ground_focus(values: Iterable[Any], allowed: Iterable[str]) -> List[str]:
    allowed_map = {value.lower(): value for value in allowed}
    out: List[str] = []
    for raw in values or []:
        text = str(raw).strip()
        if not text or text.lower() in ABSTRACT_FOCUS_TERMS:
            continue
        matched = allowed_map.get(text.lower())
        if matched is None:
            for key, value in allowed_map.items():
                if key in text.lower() or text.lower() in key:
                    matched = value
                    break
        if matched and matched not in out:
            out.append(matched)
    return out[:6]


def _default_tech_focus(state: Any) -> List[str]:
    if state.max_threat >= 0.55:
        return ["Bronze Working", "Warrior Code", "The Wheel"]
    if state.cities >= 2:
        return ["Pottery", "Currency", "Writing", "Map Making"]
    return ["Pottery", "The Wheel", "Currency"]


def _default_build_focus(state: Any) -> List[str]:
    if state.max_threat >= 0.55:
        return ["Warriors", "Barracks", "City Walls", "Granary"]
    if state.cities < 3:
        return ["Settlers", "Workers", "Granary"]
    return ["Granary", "Library", "Marketplace", "Workers"]


def _merge_focus(left: Iterable[str], right: Iterable[str]) -> List[str]:
    out: List[str] = []
    for value in list(left or []) + list(right or []):
        if value and value not in out:
            out.append(value)
    return out[:6]


def _grounded_notes(notes: str, reasons: List[str]) -> str:
    if not reasons:
        return notes
    suffix = "grounded=" + ",".join(reasons[:4])
    return f"{notes}; {suffix}" if notes else suffix


def _record_grounding(blackboard: Any,
                      before: GoalVector,
                      after: GoalVector,
                      reasons: List[str]) -> None:
    if not reasons:
        return
    blackboard.bump("goal_grounding.adjusted")
    for reason in reasons:
        blackboard.bump(f"goal_grounding.{reason}")
    blackboard.write_memory(
        namespace="goal_grounding",
        key=f"turn:{getattr(blackboard, 'turn', 0)}",
        value={
            "reasons": list(reasons),
            "before": before.as_dict(),
            "after": after.as_dict(),
        },
        writer="strategist",
        tags=["goal", "grounding", "llm_to_tensor"],
        allow_cross_writer=True,
    )
