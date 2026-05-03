"""Quest reward surfaces for small CivTeam arena training and probes.

Quests turn natural-language civilization goals into measurable reward
components. The raw arena score remains available, but learning can optimize a
mission-specific objective such as peaceful settlement instead of treating every
city gain as equivalent.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

from civrealm.civ_team.envs.quest_action_proxy import quest_action_proxy


QUEST_IDS = (
    "score_delta",
    "peaceful_expansion",
    "territorial_expansion",
    "conquest_expansion",
)


def evaluate_arena_quest(metrics: Mapping[str, Any],
                         trace: Sequence[Mapping[str, Any]],
                         first_observation: Mapping[str, Any],
                         *,
                         controlled_civ: int = 0,
                         objective_id: str = "score_delta") -> Dict[str, Any]:
    """Evaluate a whole-episode quest reward for a controlled civ."""

    objective_id = str(objective_id)
    if objective_id not in QUEST_IDS:
        raise ValueError(f"unknown quest objective {objective_id!r}")
    base = _episode_components(metrics, trace, first_observation, controlled_civ)
    if objective_id == "score_delta":
        reward = base["raw_score_delta"]
    elif objective_id == "peaceful_expansion":
        reward = (
            4.0 * base["city_gain"]
            + 0.7 * base["settle_city_events"]
            + 0.25 * base["build_settler_events"]
            + 0.2 * base["population_gain"]
            + 0.3 * base["tech_gain"]
            - 3.5 * base["aggressive_military_events"]
            - 2.0 * base["negative_relation"]
        )
    elif objective_id == "territorial_expansion":
        reward = (
            3.2 * base["city_gain"]
            + 0.5 * base["settle_city_events"]
            + 1.2 * base["successful_attacks"]
            + 0.15 * base["population_gain"]
            - 0.4 * base["negative_relation"]
        )
    else:
        reward = (
            2.0 * base["city_gain"]
            + 2.5 * base["successful_attacks"]
            + 0.35 * base["military_gain"]
            + 1.0 * base["negative_relation"]
            - 0.7 * base["settle_city_events"]
        )
    return {
        "objective_id": objective_id,
        "reward": float(reward),
        "components": base,
        "description": _description(objective_id),
    }


def quest_step_bonus(objective_id: str,
                     info: Mapping[str, Any],
                     controlled_civ: int) -> float:
    """Small per-step shaping bonus for role/civ training wrappers."""

    events = [
        e for e in (info.get("events") or [])
        if int(e.get("civ_id", -1)) == int(controlled_civ)
    ]
    objective_id = str(objective_id)
    if objective_id == "peaceful_expansion":
        return (
            0.45 * _count(events, "engineer", "settle_city")
            + 0.2 * _count(events, "governor", "build_settler")
            + 0.1 * _count(events, "diplomacy", "offer_peace")
            - 0.7 * _count_aggression(events)
        )
    if objective_id == "territorial_expansion":
        return (
            0.35 * _count(events, "engineer", "settle_city")
            + 0.3 * _count_successful_attacks(events)
        )
    if objective_id == "conquest_expansion":
        return (
            0.35 * _count_aggression(events)
            + 0.75 * _count_successful_attacks(events)
            + 0.2 * _count(events, "governor", "build_unit")
            + 0.15 * _count(events, "economy", "war_budget")
            + 0.1 * _count(events, "diplomacy", "denounce")
            + 0.1 * _count(events, "diplomacy", "demand_tribute")
            - 0.2 * _count(events, "diplomacy", "offer_peace")
        )
    return 0.0


def _episode_components(metrics: Mapping[str, Any],
                        trace: Sequence[Mapping[str, Any]],
                        first_observation: Mapping[str, Any],
                        controlled_civ: int) -> Dict[str, float]:
    final = (metrics.get("final_civs") or {}).get(str(controlled_civ), {})
    start = first_observation.get("self") or {}
    relation_values = [
        float(v) for v in (metrics.get("relations") or {}).values()
    ]
    negative_relation = sum(max(0.0, -v) for v in relation_values)
    final_scores = metrics.get("final_scores") or {}
    opponent_scores = [
        float(v) for k, v in final_scores.items()
        if int(k) != int(controlled_civ)
    ]
    raw_score_delta = float(final_scores.get(controlled_civ, final_scores.get(str(controlled_civ), 0.0)))
    raw_score_delta -= sum(opponent_scores) / max(len(opponent_scores), 1)
    events = _own_events(trace, controlled_civ)
    return {
        "raw_score_delta": raw_score_delta,
        "city_gain": _float(final.get("cities")) - _float(start.get("cities")),
        "population_gain": _float(final.get("population")) - _float(start.get("population")),
        "military_gain": _float(final.get("military")) - _float(start.get("military")),
        "tech_gain": _float(final.get("tech_count")) - len(start.get("techs") or []),
        "settle_city_events": _count(events, "engineer", "settle_city"),
        "build_settler_events": _count(events, "governor", "build_settler"),
        "aggressive_military_events": _count_aggression(events),
        "successful_attacks": _count_successful_attacks(events),
        "negative_relation": negative_relation,
    }


def _own_events(trace: Sequence[Mapping[str, Any]],
                controlled_civ: int) -> list[Mapping[str, Any]]:
    return [
        event
        for row in trace
        for event in row.get("events", [])
        if int(event.get("civ_id", -1)) == int(controlled_civ)
    ]


def _count(events: Sequence[Mapping[str, Any]], kind: str, action: str) -> int:
    return sum(1 for e in events if e.get("kind") == kind and e.get("action") == action)


def _count_aggression(events: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        1 for e in events
        if e.get("kind") == "military" and e.get("action") in {"attack", "raid"}
    )


def _count_successful_attacks(events: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        1 for e in events
        if e.get("kind") == "military" and e.get("outcome") == "success"
    )


def _description(objective_id: str) -> str:
    return {
        "score_delta": "maximize the default arena score difference",
        "peaceful_expansion": "gain cities through settlement while avoiding aggression",
        "territorial_expansion": "gain territory through settlement or controlled force",
        "conquest_expansion": "gain territory primarily through military pressure",
    }[objective_id]


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
