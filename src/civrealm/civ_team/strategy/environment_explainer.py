"""Compact environment explanations for LLM brains and tensor executors.

Small LLMs should not infer Freeciv state from raw dictionaries. This module
turns observations, legal affordances, and blackboard beliefs into a typed
frame that says what is happening, which agents should care, and what tactical
roles should execute.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Mapping

from civrealm.civ_team.architecture.information_flow import InformationSignal
from civrealm.civ_team.runtime.domain_model.state_summary import count_entities


@dataclass(frozen=True)
class EnvironmentFrame:
    turn: int
    phase: str
    summary: str
    facts: Dict[str, Any]
    pressures: Dict[str, float]
    affordances: Dict[str, Any]
    risks: List[str]
    opportunities: List[str]
    agent_focus: List[str]
    tensor_directives: Dict[str, List[str]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def explain_environment(info: Mapping[str, Any],
                        observation: Any,
                        blackboard: Any) -> Dict[str, Any]:
    """Build and publish a low-token explanation of the current game state."""

    frame = build_environment_frame(info, observation, blackboard)
    data = frame.to_dict()
    turn = frame.turn
    if hasattr(blackboard, "set_shared_state"):
        blackboard.set_shared_state("environment_frame", data, "environment_explainer")
    if hasattr(blackboard, "write_memory"):
        blackboard.write_memory(
            namespace="environment_frame",
            key=f"turn:{turn}",
            value=data,
            writer="environment_explainer",
            tags=["environment", "explanation", frame.phase],
            allow_cross_writer=True,
        )
    if hasattr(blackboard, "publish_signal"):
        blackboard.publish_signal(InformationSignal(
            "env.explanation",
            "environment_explainer",
            turn,
            data,
            provenance=("environment_explainer",),
            tags=("environment", "explanation", frame.phase),
        ))
    return data


def build_environment_frame(info: Mapping[str, Any],
                            observation: Any,
                            blackboard: Any) -> EnvironmentFrame:
    info = info or {}
    obs = observation if isinstance(observation, dict) else {}
    available = info.get("available_actions") or {}
    relations = getattr(blackboard, "foreign_relations", {}) or {}
    fronts = getattr(blackboard, "fronts", {}) or {}

    turn = _int(info.get("turn", getattr(blackboard, "turn", 0)), 0)
    cities = count_entities(dict(info), obs, "city")
    units = count_entities(dict(info), obs, "unit")
    enemy_units = count_entities(dict(info), obs, "others_unit")
    enemy_cities = count_entities(dict(info), obs, "others_city")
    visible_players = count_entities(dict(info), obs, "others_player")
    goal = _goal_dict(getattr(blackboard, "goals", {}))
    target_city_floor = _target_city_floor(goal, turn)
    max_threat = max(
        [_float(fronts.get("max_threat", 0.0), 0.0)]
        + [_float(_attr(rel, "threat", 0.0), 0.0) for rel in relations.values()]
    )
    mean_trust = _mean(
        [_float(_attr(rel, "trust", 0.5), 0.5) for rel in relations.values()],
        0.5,
    )
    action_text = " ".join(_flatten(available)).lower().replace("_", " ")
    affordances = {
        "ctrl_types": sorted(str(k) for k in available),
        "actor_counts": {
            str(ctrl): len(actors or {})
            for ctrl, actors in available.items()
        },
        "can_found_city": "build city" in action_text,
        "can_improve_land": any(x in action_text for x in ("build road", "irrigation", "mine")),
        "can_choose_production": bool((available.get("city") or {})),
        "can_choose_tech": bool((available.get("tech") or {})),
        "can_diplomacy": bool((available.get("dipl") or {}) or (available.get("player") or {})),
    }
    pressures = {
        "expansion": _expansion_pressure(cities, target_city_floor),
        "defense": min(1.0, max(max_threat, enemy_units / max(units + 1, 1))),
        "science": 0.65 if affordances["can_choose_tech"] and cities >= 2 else 0.25,
        "diplomacy": min(1.0, visible_players / 3.0 + (0.2 if mean_trust >= 0.6 else 0.0)),
        "development": 0.70 if cities > 0 and not affordances["can_improve_land"] else 0.35,
    }
    phase = _phase(turn, cities, visible_players, pressures)
    risks = _risks(cities, units, enemy_units, pressures, max_threat)
    opportunities = _opportunities(cities, affordances, pressures, mean_trust)
    agent_focus = _agent_focus(phase, pressures, affordances)
    tensor_directives = _tensor_directives(
        phase,
        pressures,
        affordances,
        cities=cities,
        target_city_floor=target_city_floor,
    )
    summary = (
        f"turn={turn} phase={phase} cities={cities} units={units} "
        f"enemy_units={enemy_units} threat={max_threat:.2f} "
        f"focus={','.join(agent_focus[:3])}"
    )
    return EnvironmentFrame(
        turn=turn,
        phase=phase,
        summary=summary,
        facts={
            "cities": cities,
            "units": units,
            "enemy_units": enemy_units,
            "enemy_cities": enemy_cities,
            "visible_players": visible_players,
            "target_city_floor": target_city_floor,
            "max_threat": max_threat,
            "mean_trust": mean_trust,
            "gold": _player_number(obs, info, "gold"),
        },
        pressures={k: round(v, 4) for k, v in pressures.items()},
        affordances=affordances,
        risks=risks,
        opportunities=opportunities,
        agent_focus=agent_focus,
        tensor_directives=tensor_directives,
    )


def _phase(turn: int, cities: int, visible_players: int,
           pressures: Mapping[str, float]) -> str:
    if pressures.get("defense", 0.0) >= 0.60:
        return "crisis_defense"
    if turn <= 5 or cities <= 1:
        return "founding"
    if pressures.get("expansion", 0.0) >= 0.35:
        return "expansion_race"
    if visible_players > 0 and pressures.get("diplomacy", 0.0) >= 0.35:
        return "contact_management"
    if pressures.get("science", 0.0) >= 0.55:
        return "economic_compounding"
    return "consolidation"


def _risks(cities: int, units: int, enemy_units: int,
           pressures: Mapping[str, float], max_threat: float) -> List[str]:
    risks: List[str] = []
    if cities < 2:
        risks.append("single_city_snowball_risk")
    if pressures.get("defense", 0.0) >= 0.55 or enemy_units > units:
        risks.append("military_overrun_risk")
    if max_threat >= 0.45 and pressures.get("expansion", 0.0) > 0.35:
        risks.append("greedy_expansion_under_contact")
    return risks or ["no_major_immediate_risk"]


def _opportunities(cities: int, affordances: Mapping[str, Any],
                   pressures: Mapping[str, float], mean_trust: float) -> List[str]:
    opps: List[str] = []
    if affordances.get("can_found_city"):
        opps.append("convert_settler_into_city")
    if affordances.get("can_choose_production") and pressures.get("expansion", 0.0) > 0.25:
        opps.append("queue_settlers_or_workers")
    if cities >= 2 and affordances.get("can_choose_tech"):
        opps.append("compound_with_economy_or_science_tech")
    if affordances.get("can_diplomacy") and mean_trust >= 0.5:
        opps.append("use_reciprocal_diplomacy_for_buffer")
    return opps or ["preserve_legal_action_throughput"]


def _agent_focus(phase: str, pressures: Mapping[str, float],
                 affordances: Mapping[str, Any]) -> List[str]:
    focus: List[str] = []
    if pressures.get("defense", 0.0) >= 0.55:
        focus.extend(["military", "governor", "diplomat"])
    if pressures.get("expansion", 0.0) >= 0.35:
        focus.extend(["engineer", "governor", "settlement_planner"])
    if pressures.get("science", 0.0) >= 0.55 or affordances.get("can_choose_tech"):
        focus.extend(["science", "research_planner"])
    if phase == "contact_management":
        focus.extend(["diplomat", "threat_map"])
    return _dedupe(focus + ["strategist", "economy"])


def _tensor_directives(phase: str, pressures: Mapping[str, float],
                       affordances: Mapping[str, Any],
                       *,
                       cities: int,
                       target_city_floor: int) -> Dict[str, List[str]]:
    governor = ["preserve_growth"]
    engineer = ["avoid_idle_units"]
    military = ["screen_cities"]
    economy = ["keep_balanced_rates"]
    if pressures.get("expansion", 0.0) >= 0.35:
        governor = ["prefer_settlers", "prefer_workers", "avoid_coinage"]
        engineer = ["found_city_if_legal", "connect_cities", "scout"]
        if cities >= 3 and cities < target_city_floor:
            governor.extend([
                "queue_fourth_settler_before_wonder",
                "fourth_city_before_compounding",
            ])
            engineer.extend(["settle_fourth_city", "avoid_worker_jobs_for_settlers"])
    if pressures.get("defense", 0.0) >= 0.55:
        governor = ["prefer_defenders", "prefer_barracks_or_walls"]
        military = ["fortify_chokepoints", "screen_cities", "avoid_suicidal_attacks"]
    if phase == "economic_compounding":
        governor.append("prefer_library_marketplace_granary")
        economy = ["favor_science_if_safe"]
    if affordances.get("can_improve_land"):
        engineer.append("improve_best_tile")
    return {
        "governor": _dedupe(governor),
        "engineer": _dedupe(engineer),
        "military": _dedupe(military),
        "economy": _dedupe(economy),
    }


def _goal_dict(goal: Any) -> Dict[str, Any]:
    if hasattr(goal, "as_dict"):
        data = goal.as_dict()
    elif isinstance(goal, Mapping):
        data = goal
    else:
        data = {}
    return dict(data) if isinstance(data, Mapping) else {}


def _target_city_floor(goal: Mapping[str, Any], turn: int) -> int:
    expansion = _float(goal.get("expansion", goal.get("expansion_weight", 0.25)), 0.25)
    focus_text = " ".join(_flatten(goal.get("build_focus") or [])).lower()
    target = 3
    if expansion >= 0.50 or any(term in focus_text for term in ("settler", "worker")):
        target = 4
    if expansion >= 0.68 and turn >= 20:
        target = 5
    return target


def _expansion_pressure(cities: int, target_city_floor: int) -> float:
    if cities >= target_city_floor:
        return 0.0
    deficit = max(0, target_city_floor - cities)
    pressure = deficit / max(2.0, target_city_floor - 1.0)
    return min(1.0, max(0.40, pressure))


def _player_number(observation: Mapping[str, Any], info: Mapping[str, Any],
                   field: str) -> float:
    own = info.get("my_player_id", 0)
    player = (observation.get("player") or {}).get(own) or (observation.get("player") or {}).get(str(own)) or {}
    return _float(player.get(field, 0.0), 0.0) if isinstance(player, dict) else 0.0


def _flatten(value: Any) -> List[str]:
    if isinstance(value, Mapping):
        out: List[str] = []
        for key, item in value.items():
            out.append(str(key))
            out.extend(_flatten(item))
        return out
    if isinstance(value, (list, tuple, set)):
        return [text for item in value for text in _flatten(item)]
    return [str(value)]


def _dedupe(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out


def _attr(obj: Any, key: str, default: Any) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _mean(values: List[float], default: float) -> float:
    return sum(values) / len(values) if values else default
