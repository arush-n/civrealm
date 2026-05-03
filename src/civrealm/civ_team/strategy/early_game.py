"""Early-game openings and lightweight strategic evolution.

The opening phase is where bad strategy compounds fastest: weak settling,
missing workers, delayed defense, and unfocused tech can poison the entire run.
This module turns early-game state into named openings that both LLM brains and
tensor executors can share.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.runtime.domain_model.state_summary import count_entities


EARLY_GAME_MAX_TURN = 40


@dataclass(frozen=True)
class EarlyGameState:
    turn: int
    cities: int
    units: int
    enemy_units: int
    enemy_cities: int
    visible_players: int
    max_threat: float
    mean_trust: float
    has_settler_action: bool
    has_worker_action: bool
    has_city_production: bool
    current_gold: float = 0.0

    @property
    def phase(self) -> str:
        if self.max_threat >= 0.55 or self.enemy_units > self.units:
            return "defensive_contact"
        if self.turn <= 5 or self.cities <= 1:
            return "bootstrap"
        if self.visible_players > 0:
            return "contact"
        if self.cities < 3 and self.turn <= EARLY_GAME_MAX_TURN:
            return "expansion"
        return "consolidation"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["phase"] = self.phase
        return data


@dataclass(frozen=True)
class OpeningPlan:
    name: str
    purpose: str
    goal_weights: Dict[str, float]
    tech_focus: Tuple[str, ...]
    build_focus: Tuple[str, ...]
    unit_orders: Tuple[str, ...]
    city_focus: Tuple[str, ...]
    llm_replan_interval: int
    advisor_priority: Tuple[str, ...]
    risk: str

    def to_goal(self, notes: str = "") -> GoalVector:
        return GoalVector(
            expansion_weight=float(self.goal_weights.get("expansion", 0.25)),
            military_weight=float(self.goal_weights.get("military", 0.25)),
            tech_weight=float(self.goal_weights.get("tech", 0.25)),
            diplomacy_weight=float(self.goal_weights.get("diplomacy", 0.25)),
            tech_focus=list(self.tech_focus),
            build_focus=list(self.build_focus),
            notes=(notes or self.purpose)[:200],
        ).normalized()

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        for key in ("tech_focus", "build_focus", "unit_orders", "city_focus", "advisor_priority"):
            data[key] = list(data[key])
        return data


@dataclass
class OpeningEvolutionStore:
    """Tiny bandit-style memory over openings without weight training."""

    outcomes: Dict[str, List[float]] = field(default_factory=dict)
    exploration: float = 0.35

    def record(self, opening: str, reward: float) -> None:
        self.outcomes.setdefault(str(opening), []).append(float(reward))

    def score_bonus(self, opening: str) -> float:
        total = sum(len(v) for v in self.outcomes.values())
        plays = len(self.outcomes.get(opening, []))
        if plays == 0:
            return self.exploration
        mean = sum(self.outcomes[opening]) / max(plays, 1)
        ucb = math.sqrt(math.log(total + 1.0) / plays)
        return 0.15 * mean + self.exploration * ucb

    def snapshot(self) -> Dict[str, Any]:
        return {
            name: {
                "plays": len(values),
                "mean_reward": sum(values) / max(len(values), 1),
            }
            for name, values in sorted(self.outcomes.items())
        }


DEFAULT_OPENINGS: Tuple[OpeningPlan, ...] = (
    OpeningPlan(
        name="rapid_expansion",
        purpose="Grow to 3 cities quickly while threats are low.",
        goal_weights={"expansion": 0.60, "military": 0.12, "tech": 0.18, "diplomacy": 0.10},
        tech_focus=("Pottery", "The Wheel", "Currency"),
        build_focus=("Settlers", "Workers", "Granary"),
        unit_orders=("build city", "road_network", "scout"),
        city_focus=("Settlers", "Workers", "Granary"),
        llm_replan_interval=6,
        advisor_priority=("settlement_planner", "city_plan", "research_planner"),
        risk="greedy if an enemy is nearby",
    ),
    OpeningPlan(
        name="safe_expansion",
        purpose="Expand while reserving production for basic defense.",
        goal_weights={"expansion": 0.42, "military": 0.28, "tech": 0.18, "diplomacy": 0.12},
        tech_focus=("Bronze Working", "Pottery", "The Wheel"),
        build_focus=("Settlers", "Warriors", "Barracks", "Granary"),
        unit_orders=("build city", "fortify", "road_network"),
        city_focus=("Settlers", "Warriors", "Barracks"),
        llm_replan_interval=4,
        advisor_priority=("defense_planner", "settlement_planner", "city_plan"),
        risk="slower economy than pure expansion",
    ),
    OpeningPlan(
        name="science_economy",
        purpose="Stabilize cities and rush early economic/science compounding.",
        goal_weights={"expansion": 0.24, "military": 0.12, "tech": 0.48, "diplomacy": 0.16},
        tech_focus=("Writing", "Currency", "Pottery", "Map Making"),
        build_focus=("Library", "Marketplace", "Granary", "Workers"),
        unit_orders=("improve_land", "road_network", "scout"),
        city_focus=("Library", "Marketplace", "Granary"),
        llm_replan_interval=7,
        advisor_priority=("research_planner", "economy_planner", "city_plan"),
        risk="vulnerable before defense is online",
    ),
    OpeningPlan(
        name="defensive_contact",
        purpose="Survive first contact and deter hostile pressure.",
        goal_weights={"expansion": 0.12, "military": 0.58, "tech": 0.18, "diplomacy": 0.12},
        tech_focus=("Bronze Working", "Warrior Code", "The Wheel"),
        build_focus=("Warriors", "Barracks", "City Walls", "Granary"),
        unit_orders=("fortify", "sentry", "screen_city"),
        city_focus=("Warriors", "Barracks", "City Walls"),
        llm_replan_interval=3,
        advisor_priority=("defense_planner", "threat_map", "city_plan"),
        risk="can stall expansion if threat estimate is wrong",
    ),
    OpeningPlan(
        name="contact_diplomacy",
        purpose="Use early contact for peace, map knowledge, and trade while staying cautious.",
        goal_weights={"expansion": 0.22, "military": 0.18, "tech": 0.22, "diplomacy": 0.38},
        tech_focus=("Writing", "Currency", "Map Making"),
        build_focus=("Marketplace", "Granary", "Settlers"),
        unit_orders=("scout", "hold_border", "road_network"),
        city_focus=("Marketplace", "Granary", "Settlers"),
        llm_replan_interval=4,
        advisor_priority=("threat_map", "defense_planner", "economy_planner"),
        risk="bad concessions if diplomacy is ungrounded",
    ),
)


def extract_early_game_state(info: Mapping[str, Any],
                             observation: Any,
                             blackboard: Any) -> EarlyGameState:
    relations = getattr(blackboard, "foreign_relations", {}) or {}
    threats = [_float(_attr(rel, "threat", 0.0), 0.0) for rel in relations.values()]
    trusts = [_float(_attr(rel, "trust", 0.5), 0.5) for rel in relations.values()]
    available = (info or {}).get("available_actions") or {}
    return EarlyGameState(
        turn=_int((info or {}).get("turn", getattr(blackboard, "turn", 0)), 0),
        cities=count_entities(dict(info or {}), observation, "city"),
        units=count_entities(dict(info or {}), observation, "unit"),
        enemy_units=count_entities(dict(info or {}), observation, "others_unit"),
        enemy_cities=count_entities(dict(info or {}), observation, "others_city"),
        visible_players=count_entities(dict(info or {}), observation, "others_player"),
        max_threat=max(threats, default=0.0),
        mean_trust=sum(trusts) / max(len(trusts), 1) if trusts else 0.5,
        has_settler_action=_available_text_contains(available, ("build city", "settler")),
        has_worker_action=_available_text_contains(available, ("road", "mine", "irrigation")),
        has_city_production=bool((available.get("city") or {})),
        current_gold=_player_number(observation, info, "gold"),
    )


def select_opening(state: EarlyGameState,
                   *,
                   evolution: Optional[OpeningEvolutionStore] = None,
                   openings: Sequence[OpeningPlan] = DEFAULT_OPENINGS) -> Tuple[OpeningPlan, Dict[str, float]]:
    scores: Dict[str, float] = {}
    for plan in openings:
        score = _base_opening_score(plan.name, state)
        if evolution is not None:
            score += evolution.score_bonus(plan.name)
        scores[plan.name] = score
    best = max(openings, key=lambda plan: scores[plan.name])
    return best, scores


def opening_by_name(name: str,
                    openings: Sequence[OpeningPlan] = DEFAULT_OPENINGS
                    ) -> Optional[OpeningPlan]:
    for plan in openings:
        if plan.name == name:
            return plan
    return None


def apply_opening_to_goal(goal: GoalVector,
                          plan: OpeningPlan,
                          state: EarlyGameState,
                          *,
                          blend: float = 0.75) -> GoalVector:
    opening = plan.to_goal()
    blend = max(0.0, min(1.0, blend))
    merged = GoalVector(
        expansion_weight=_mix(goal.expansion_weight, opening.expansion_weight, blend),
        military_weight=_mix(goal.military_weight, opening.military_weight, blend),
        tech_weight=_mix(goal.tech_weight, opening.tech_weight, blend),
        diplomacy_weight=_mix(goal.diplomacy_weight, opening.diplomacy_weight, blend),
        primary_rival_player_id=goal.primary_rival_player_id,
        tech_focus=_merge_lists(goal.tech_focus, opening.tech_focus),
        build_focus=_merge_lists(goal.build_focus, opening.build_focus),
        stance=dict(goal.stance),
        notes=f"{goal.notes}; opening={plan.name} blend={blend:.2f} phase={state.phase}" if goal.notes else f"opening={plan.name} blend={blend:.2f} phase={state.phase}",
    )
    return merged.normalized()


def opening_blend_for_goal(goal: GoalVector,
                           plan: OpeningPlan,
                           state: EarlyGameState) -> float:
    """Choose how strongly an opening may reshape an LLM/council goal.

    Openings are guardrails, not a permanent policy override. Early bootstrap
    and real contact threats stay conservative, but once the civ has a minimal
    base, strong non-opening intent should survive so downstream tensor agents
    can be tested against distinct strategic orders.
    """
    g = goal.normalized()
    goal_axis, goal_weight = _dominant_goal_axis(g)
    if state.turn <= 3 or state.cities <= 1:
        if goal_axis == "military" and goal_weight >= 0.65:
            return 0.30
        if goal_axis == "diplomacy" and goal_weight >= 0.65 and state.visible_players > 0:
            return 0.40
        return 0.75
    if state.max_threat >= 0.55 or state.enemy_units > state.units:
        return 0.85

    plan_axis = max(plan.goal_weights, key=lambda key: float(plan.goal_weights.get(key, 0.0)))

    if goal_axis != plan_axis and goal_weight >= 0.65:
        if goal_axis == "military":
            return 0.25 if state.visible_players > 0 or state.enemy_units > 0 else 0.35
        if goal_axis == "diplomacy" and state.visible_players > 0:
            return 0.30
        if goal_axis == "tech" and state.cities >= 2 and state.max_threat < 0.35:
            return 0.35
        return 0.40
    if goal_axis == plan_axis and goal_weight >= 0.55:
        return 0.80
    return 0.75


def early_game_context(info: Mapping[str, Any],
                       observation: Any,
                       blackboard: Any) -> Dict[str, Any]:
    state = extract_early_game_state(info, observation, blackboard)
    evolution = _evolution_from_memory(blackboard)
    plan, scores = select_opening(state, evolution=evolution)
    context = {
        "state": state.to_dict(),
        "selected_opening": plan.to_dict(),
        "opening_scores": {k: round(v, 4) for k, v in sorted(scores.items())},
        "evolution": evolution.snapshot(),
        "orchestration": {
            "llm_replan_interval": plan.llm_replan_interval,
            "advisor_priority": list(plan.advisor_priority),
            "tensor_roles": ["engineer", "governor", "military", "economy"],
            "llm_roles": ["strategist", "science", "diplomat"],
        },
    }
    if hasattr(blackboard, "write_memory"):
        blackboard.write_memory(
            namespace="early_game",
            key=f"turn:{state.turn}",
            value=context,
            writer="strategist",
            tags=["early_game", "opening", plan.name],
            allow_cross_writer=True,
        )
    if hasattr(blackboard, "set_shared_state"):
        blackboard.set_shared_state("opening_plan", context, "strategist")
    return context


def record_opening_outcome(blackboard: Any,
                           opening: str,
                           reward: float,
                           *,
                           turn: Optional[int] = None) -> None:
    if not hasattr(blackboard, "write_memory"):
        return
    key = f"{opening}:{turn if turn is not None else getattr(blackboard, 'turn', 0)}"
    blackboard.write_memory(
        namespace="early_game.outcomes",
        key=key,
        value={"opening": opening, "reward": float(reward)},
        writer="early_game",
        tags=["early_game", "outcome", opening],
        allow_cross_writer=True,
    )


def current_opening_name(blackboard: Any) -> Optional[str]:
    plan = getattr(blackboard, "opening_plan", {}) or {}
    selected = plan.get("selected_opening") if isinstance(plan, Mapping) else {}
    if isinstance(selected, Mapping) and selected.get("name"):
        return str(selected["name"])
    return None


def record_current_opening_outcome(blackboard: Any,
                                   reward: float,
                                   *,
                                   turn: Optional[int] = None) -> None:
    opening = current_opening_name(blackboard)
    if opening is None:
        return
    record_opening_outcome(blackboard, opening, reward, turn=turn)


def _base_opening_score(name: str, state: EarlyGameState) -> float:
    score = 0.0
    if name == "rapid_expansion":
        score += 1.0 if state.cities < 3 else -0.4
        score += 0.4 if state.has_settler_action else 0.0
        score += 0.3 if state.enemy_units == 0 and state.max_threat < 0.35 else -0.6
        score += 0.2 if state.phase in {"bootstrap", "expansion"} else 0.0
    elif name == "safe_expansion":
        score += 0.6 if state.cities < 3 else 0.0
        score += 0.5 if 0.25 <= state.max_threat < 0.6 else 0.0
        score += 0.2 if state.has_city_production else 0.0
    elif name == "science_economy":
        score += 0.5 if state.cities >= 2 else -0.1
        score += 0.4 if state.max_threat < 0.35 else -0.4
        score += 0.2 if state.has_worker_action else 0.0
    elif name == "defensive_contact":
        score += 1.2 if state.max_threat >= 0.55 else 0.0
        score += 0.6 if state.enemy_units > state.units else 0.0
        score += 0.2 if state.visible_players > 0 else 0.0
    elif name == "contact_diplomacy":
        score += 0.8 if state.visible_players > 0 else -0.2
        score += 0.3 if state.mean_trust >= 0.45 else -0.2
        score += 0.2 if state.max_threat < 0.55 else -0.3
    return score


def _evolution_from_memory(blackboard: Any) -> OpeningEvolutionStore:
    store = OpeningEvolutionStore()
    memory = getattr(blackboard, "memory", None)
    if memory is None:
        return store
    for record in memory.query(namespace="early_game.outcomes", limit=64):
        value = record.value if isinstance(record.value, dict) else {}
        opening = value.get("opening")
        if opening:
            store.record(str(opening), _float(value.get("reward", 0.0), 0.0))
    return store


def _available_text_contains(available: Mapping[str, Any], needles: Iterable[str]) -> bool:
    text = " ".join(_flatten_keys(available)).lower().replace("_", " ")
    return any(needle in text for needle in needles)


def _flatten_keys(value: Any) -> List[str]:
    if isinstance(value, Mapping):
        out: List[str] = []
        for key, item in value.items():
            out.append(str(key))
            out.extend(_flatten_keys(item))
        return out
    if isinstance(value, (list, tuple, set)):
        out: List[str] = []
        for item in value:
            out.extend(_flatten_keys(item))
        return out
    return [str(value)]


def _player_number(observation: Any, info: Mapping[str, Any], field: str) -> float:
    obs = observation if isinstance(observation, dict) else {}
    own = (info or {}).get("my_player_id", 0)
    player = (obs.get("player") or {}).get(own) or (obs.get("player") or {}).get(str(own)) or {}
    return _float(player.get(field, 0.0), 0.0) if isinstance(player, dict) else 0.0


def _merge_lists(left: Sequence[Any], right: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for value in list(left or []) + list(right or []):
        text = str(value)
        if text and text not in out:
            out.append(text)
    return out


def _mix(old: float, new: float, blend: float) -> float:
    return (1.0 - blend) * old + blend * new


def _dominant_goal_axis(goal: GoalVector) -> Tuple[str, float]:
    weights = {
        "expansion": float(goal.expansion_weight),
        "military": float(goal.military_weight),
        "tech": float(goal.tech_weight),
        "diplomacy": float(goal.diplomacy_weight),
    }
    axis = max(weights, key=weights.__getitem__)
    return axis, weights[axis]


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
