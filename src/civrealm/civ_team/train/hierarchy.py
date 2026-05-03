"""Hierarchical trace contracts for LLM brains and tensor executors.

The intended CivTeam hierarchy is explicit here:

* LLM/advisor "brains" produce civilization commands: goals, stances, research
  focus, build focus, and threat posture.
* Tensor/heuristic "hands" execute legal Freeciv actions conditioned on those
  commands.

These helpers turn JSONL traces into offline training examples without starting
Freeciv, so we can warm-start and audit the hierarchy cheaply.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from civrealm.civ_team.train.trace_dataset import CTRL_ORDER, ROLE_ORDER


COMMAND_FEATURE_NAMES = (
    "goal.expansion",
    "goal.military",
    "goal.tech",
    "goal.diplomacy",
    "goal.has_primary_rival",
    "goal.has_tech_focus",
    "goal.has_build_focus",
    "front.max_threat",
    "front.mean_trust",
    "flag.need_defense",
    "flag.need_diplomacy",
    "frame.pressure.expansion",
    "frame.pressure.defense",
    "frame.pressure.science",
    "frame.pressure.diplomacy",
    "frame.pressure.development",
    "frame.affordance.can_found_city",
    "frame.affordance.can_improve_land",
    "frame.affordance.can_choose_production",
    "frame.affordance.can_choose_tech",
    "agent_state.has_context",
    "agent_state.has_delegation",
    "agent_state.delegated",
    "agent_state.process_self",
    "agent_state.contexts_seen_log",
    "agent_state.actions_selected_log",
    "agent_state.memory_refs_log",
    "agent_context.pressure.expansion",
    "agent_context.pressure.defense",
    "agent_context.pressure.science",
    "agent_context.pressure.diplomacy",
    "agent_context.legal_ctrl_count",
    "persona.risk_tolerance",
    "persona.legitimacy",
    "persona.loyalty_to_identity",
    "persona.age_log",
    "persona.tenure_log",
)

ACTION_CATEGORY_ORDER = [
    "settlement",
    "infrastructure",
    "exploration",
    "defense",
    "city_growth",
    "city_economy",
    "city_military",
    "research",
    "economy_policy",
    "diplomacy",
    "other",
]

EXECUTOR_FEATURE_NAMES = (
    list(COMMAND_FEATURE_NAMES)
    + [f"role.{name}" for name in ROLE_ORDER]
    + [f"ctrl.{name}" for name in CTRL_ORDER]
    + [f"category.{name}" for name in ACTION_CATEGORY_ORDER]
    + [
        "command.semantic.expansion",
        "command.semantic.infrastructure",
        "command.semantic.scouting",
        "command.semantic.defense",
        "command.semantic.science",
        "command.semantic.diplomacy",
        "command.semantic.economy",
        "actor.has_identity",
        "actor.unit.settler",
        "actor.unit.worker",
        "actor.unit.explorer",
        "actor.unit.combat",
        "actor.unit.diplomat",
        "actor.unit.transport",
        "action.align_with_goal",
        "action.matches_build_focus",
        "action.matches_tech_focus",
        "action.matches_tensor_directive",
        "action.is_settlement",
        "action.is_worker_improvement",
        "action.is_move_or_scout",
        "action.is_defensive",
        "action.is_city_settler_or_worker",
        "action.is_city_growth",
        "action.is_city_economy",
        "action.is_city_military",
        "action.is_research",
        "action.is_diplomacy",
        "action.is_idle_or_wait",
        "action.is_potentially_wasteful",
        "legal_count_log",
        "turn_log",
        "action.hash01",
    ]
)

ROUTE_EXECUTOR_FEATURE_NAMES = [
    "route.move.northwest",
    "route.move.north",
    "route.move.northeast",
    "route.move.west",
    "route.move.east",
    "route.move.southwest",
    "route.move.south",
    "route.move.southeast",
    "actor.position.x_scaled",
    "actor.position.y_scaled",
    "actor.position.x_parity",
    "actor.position.y_parity",
    "actor.city_count_scaled",
]

ECONOMY_ACTION_FEATURE_NAMES = [
    "action.focus.first_match",
    "action.economy.is_wonder",
    "action.economy.is_marketplace",
    "action.economy.is_library",
    "action.economy.is_coinage",
]

CITY_MICRO_ACTION_FEATURE_NAMES = [
    "action.city_micro.is_tile_micro",
    "actor.city.size_one",
    "actor.city.growth_incubation",
    "actor.city.tile_micro_blocked",
    "actor.city.population_cost_blocked",
    "actor.city.current_prod_warrior",
    "action.production.is_warrior",
    "action.production.is_settler",
]

CITY_TIMING_ACTION_FEATURE_NAMES = [
    "actor.city.count_known",
    "actor.city.count_scaled",
    "actor.city.pre_third_city",
    "actor.city.pre_fourth_city",
    "actor.city.size_one",
    "actor.city.growth_blocked",
    "actor.city.population_cost_blocked",
    "actor.city.growth_incubation",
    "actor.city.current_prod_warrior_or_phalanx",
    "actor.city.current_prod_settler_or_worker",
    "action.production.is_settler_or_worker",
    "action.production.is_warrior_or_phalanx",
    "action.production.is_barracks_or_walls",
    "action.production.is_granary_or_aqueduct",
    "action.production.is_coinage",
]

PIPELINE_ACTION_FEATURE_NAMES = [
    "pipeline.in_flight_settlers_scaled",
    "pipeline.settler_queue_count_scaled",
    "pipeline.city_floor_remaining_scaled",
    "pipeline.has_gold_buy",
    "route.target.known",
    "route.target.distance_scaled",
    "route.target.action_toward",
    "route.target.action_away",
    "route.target.reverses_last_move",
    "route.target.can_found_at_site",
]


def executor_feature_names(feature_variant: str = "v1") -> List[str]:
    names = list(EXECUTOR_FEATURE_NAMES)
    variant = str(feature_variant or "v1")
    if variant in {
        "route_v3", "actor_route_v3",
        "route_v4", "actor_route_v4",
        "route_v5", "actor_route_v5",
        "route_v6", "actor_route_v6",
        "route_v7", "actor_route_v7",
    }:
        names.extend(ROUTE_EXECUTOR_FEATURE_NAMES)
    if variant in {
        "route_v4", "actor_route_v4",
        "route_v5", "actor_route_v5",
        "route_v6", "actor_route_v6",
        "route_v7", "actor_route_v7",
    }:
        names.extend(ECONOMY_ACTION_FEATURE_NAMES)
    if variant in {"route_v5", "actor_route_v5"}:
        names.extend(CITY_MICRO_ACTION_FEATURE_NAMES)
    if variant in {
        "route_v6", "actor_route_v6",
        "route_v7", "actor_route_v7",
    }:
        names.extend(CITY_TIMING_ACTION_FEATURE_NAMES)
    if variant in {"route_v7", "actor_route_v7"}:
        names.extend(PIPELINE_ACTION_FEATURE_NAMES)
    return names


@dataclass(frozen=True)
class BrainCommand:
    turn: int
    source: str
    goal: Dict[str, Any]
    fronts: Dict[str, Any]
    strategic_flags: Dict[str, Any]
    notes: str = ""
    environment_frame: Dict[str, Any] = field(default_factory=dict)
    agent_state: Dict[str, Any] = field(default_factory=dict)
    government_context: Dict[str, Any] = field(default_factory=dict)
    office_persona: Dict[str, Any] = field(default_factory=dict)

    def features(self) -> List[float]:
        return command_features(self)


@dataclass(frozen=True)
class CommandedActionExample:
    command: BrainCommand
    role: str
    ctrl_type: str
    actor_id: Any
    action_name: str
    legal_actions: List[str]
    source: str
    action_category: str
    alignment_score: float
    executor_features: List[float]
    record: Dict[str, Any]


def load_hierarchy_records(paths: Iterable[str | Path]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            records.extend(json.loads(line) for line in handle if line.strip())
    return records


def records_to_commanded_examples(
    records: Iterable[Dict[str, Any]],
    *,
    executor_sources: Optional[Sequence[str]] = None,
) -> List[CommandedActionExample]:
    allowed = set(executor_sources or ["llm", "tensor_policy", "heuristic", "utility"])
    examples: List[CommandedActionExample] = []
    for record in records:
        if record.get("type") != "action" or record.get("source") not in allowed:
            continue
        action = record.get("action") or {}
        action_name = str(action.get("action_name") or "")
        if not action_name:
            continue
        command = command_from_record(record)
        category = action_category(action.get("ctrl_type"), action_name)
        alignment = command_action_alignment(command, category)
        features = executor_features_from_record(record, command, category)
        examples.append(CommandedActionExample(
            command=command,
            role=str(record.get("role") or "unknown"),
            ctrl_type=str(action.get("ctrl_type") or "unknown"),
            actor_id=action.get("actor_id"),
            action_name=action_name,
            legal_actions=[str(a) for a in record.get("legal_actions") or []],
            source=str(record.get("source") or "unknown"),
            action_category=category,
            alignment_score=alignment,
            executor_features=features,
            record=dict(record),
        ))
    return examples


def command_from_record(record: Dict[str, Any]) -> BrainCommand:
    goal = dict(record.get("goal") or {})
    fronts = dict(record.get("fronts") or {})
    flags = dict(record.get("strategic_flags") or {})
    frame = dict(record.get("environment_frame") or {})
    agent_state = dict(record.get("agent_state") or {})
    government_context = dict(record.get("government_context") or {})
    office_persona = dict(record.get("office_persona") or {})
    return BrainCommand(
        turn=int(_float(record.get("turn", 0), 0.0)),
        source="llm" if goal and record.get("source") == "llm" else "trace_goal",
        goal=goal,
        fronts=fronts,
        strategic_flags=flags,
        notes=str(goal.get("notes", "")),
        environment_frame=frame,
        agent_state=agent_state,
        government_context=government_context,
        office_persona=office_persona,
    )


def command_features(command: BrainCommand) -> List[float]:
    goal = command.goal
    fronts = command.fronts
    flags = command.strategic_flags
    frame = command.environment_frame or {}
    agent_state = command.agent_state or {}
    government_context = command.government_context or {}
    office_persona = command.office_persona or {}
    pressures = frame.get("pressures") if isinstance(frame.get("pressures"), dict) else {}
    affordances = frame.get("affordances") if isinstance(frame.get("affordances"), dict) else {}
    state_counters = agent_state.get("counters") if isinstance(agent_state.get("counters"), dict) else {}
    delegation = agent_state.get("delegation") if isinstance(agent_state.get("delegation"), dict) else {}
    ctx_pressures = government_context.get("pressures") if isinstance(government_context.get("pressures"), dict) else {}
    legal_summary = (
        government_context.get("legal_action_summary")
        if isinstance(government_context.get("legal_action_summary"), dict)
        else {}
    )
    return [
        _goal_weight(goal, "expansion"),
        _goal_weight(goal, "military"),
        _goal_weight(goal, "tech"),
        _goal_weight(goal, "diplomacy"),
        1.0 if goal.get("primary_rival") or goal.get("primary_rival_player_id") else 0.0,
        1.0 if goal.get("tech_focus") else 0.0,
        1.0 if goal.get("build_focus") else 0.0,
        _float(fronts.get("max_threat", 0.0), 0.0),
        _float(fronts.get("mean_trust", 0.5), 0.5),
        1.0 if flags.get("need_defense") else 0.0,
        1.0 if flags.get("need_diplomacy") else 0.0,
        _float(pressures.get("expansion", 0.0), 0.0),
        _float(pressures.get("defense", 0.0), 0.0),
        _float(pressures.get("science", 0.0), 0.0),
        _float(pressures.get("diplomacy", 0.0), 0.0),
        _float(pressures.get("development", 0.0), 0.0),
        1.0 if affordances.get("can_found_city") else 0.0,
        1.0 if affordances.get("can_improve_land") else 0.0,
        1.0 if affordances.get("can_choose_production") else 0.0,
        1.0 if affordances.get("can_choose_tech") else 0.0,
        1.0 if agent_state.get("context_digest") else 0.0,
        1.0 if delegation else 0.0,
        1.0 if delegation.get("mode") == "delegate" else 0.0,
        1.0 if delegation.get("mode") == "process_self" else 0.0,
        math.log1p(_float(state_counters.get("contexts_seen", 0.0), 0.0)) / 5.0,
        math.log1p(_float(state_counters.get("actions_selected", 0.0), 0.0)) / 5.0,
        math.log1p(len(agent_state.get("memory_refs") or [])) / 5.0,
        _float(ctx_pressures.get("expansion", 0.0), 0.0),
        _float(ctx_pressures.get("defense", 0.0), 0.0),
        _float(ctx_pressures.get("science", 0.0), 0.0),
        _float(ctx_pressures.get("diplomacy", 0.0), 0.0),
        min(1.0, len(legal_summary.get("ctrl_types") or []) / 6.0),
        _float(office_persona.get("risk_tolerance", 0.0), 0.0),
        _float(office_persona.get("legitimacy", 0.0), 0.0),
        _float(office_persona.get("loyalty_to_identity", 0.0), 0.0),
        math.log1p(max(0.0, _float(office_persona.get("age", 0.0), 0.0))) / 5.0,
        math.log1p(max(0.0, _float(office_persona.get("tenure", 0.0), 0.0))) / 4.0,
    ]


def executor_features_from_record(record: Dict[str, Any],
                                  command: Optional[BrainCommand] = None,
                                  category: Optional[str] = None,
                                  *,
                                  feature_variant: str = "v1") -> List[float]:
    command = command or command_from_record(record)
    action = record.get("action") or {}
    role = str(record.get("role") or "unknown")
    ctrl_type = str(action.get("ctrl_type") or "unknown")
    action_name = str(action.get("action_name") or "")
    category = category or action_category(ctrl_type, action_name)
    features = list(command.features())
    features.extend(_one_hot(role, ROLE_ORDER))
    features.extend(_one_hot(ctrl_type, CTRL_ORDER))
    features.extend(_one_hot(category, ACTION_CATEGORY_ORDER))
    features.extend(_command_semantic_features(record, command, role))
    features.extend(_actor_identity_features(record, ctrl_type))
    features.extend(_action_semantic_features(record, command, role, ctrl_type, action_name, category))
    features.extend([
        math.log1p(len(record.get("legal_actions") or [])) / 5.0,
        math.log1p(max(0, command.turn)) / 10.0,
        _bucket01(_action_hash_key(record, action_name, feature_variant)),
    ])
    variant = str(feature_variant or "v1")
    if variant in {
        "route_v3", "actor_route_v3",
        "route_v4", "actor_route_v4",
        "route_v5", "actor_route_v5",
        "route_v6", "actor_route_v6",
        "route_v7", "actor_route_v7",
    }:
        features.extend(_route_executor_features(record, action_name))
    if variant in {
        "route_v4", "actor_route_v4",
        "route_v5", "actor_route_v5",
        "route_v6", "actor_route_v6",
        "route_v7", "actor_route_v7",
    }:
        features.extend(_economy_action_features(action_name, command))
    if variant in {"route_v5", "actor_route_v5"}:
        features.extend(_city_micro_action_features(record, action_name))
    if variant in {
        "route_v6", "actor_route_v6",
        "route_v7", "actor_route_v7",
    }:
        features.extend(_city_timing_action_features(record, action_name))
    if variant in {"route_v7", "actor_route_v7"}:
        features.extend(_pipeline_action_features(record, action_name))
    return features


def action_category(ctrl_type: Any, action_name: str) -> str:
    ctrl = str(ctrl_type or "")
    norm = str(action_name or "").lower().replace("_", " ")
    if ctrl == "unit" and "build city" in norm:
        return "settlement"
    if ctrl == "unit" and any(k in norm for k in ("road", "irrigation", "mine", "cultivate", "plant")):
        return "infrastructure"
    if ctrl == "unit" and any(k in norm for k in ("fortify", "sentry", "war", "attack")):
        return "defense"
    if ctrl == "unit" and "move" in norm:
        return "exploration"
    if ctrl == "city" and any(k in norm for k in ("settlers", "workers", "granary")):
        return "city_growth"
    if ctrl == "city" and any(k in norm for k in (
        "marketplace", "library", "coinage", "pyramids", "colossus",
        "great library", "hanging gardens", "oracle", "wonder",
    )):
        return "city_economy"
    if ctrl == "city" and any(k in norm for k in ("warriors", "barracks", "phalanx", "walls")):
        return "city_military"
    if ctrl == "tech":
        return "research"
    if ctrl == "gov":
        return "economy_policy"
    if ctrl == "dipl":
        return "diplomacy"
    return "other"


def command_action_alignment(command: BrainCommand, category: str) -> float:
    defense_pressure = _defense_pressure(command)
    growth_pressure = _goal_weight(command.goal, "expansion")
    weights = {
        "settlement": _growth_when_safe(growth_pressure, defense_pressure),
        "city_growth": _growth_when_safe(growth_pressure, defense_pressure),
        "infrastructure": max(_growth_when_safe(growth_pressure, defense_pressure), _goal_weight(command.goal, "tech")),
        "exploration": _growth_when_safe(growth_pressure, defense_pressure),
        "defense": max(_goal_weight(command.goal, "military"), defense_pressure),
        "city_military": max(_goal_weight(command.goal, "military"), defense_pressure),
        "research": _goal_weight(command.goal, "tech"),
        "city_economy": max(_goal_weight(command.goal, "tech"), _goal_weight(command.goal, "diplomacy")),
        "economy_policy": _goal_weight(command.goal, "tech"),
        "diplomacy": _goal_weight(command.goal, "diplomacy"),
    }
    return max(0.0, min(1.0, weights.get(category, 0.25)))


def _growth_when_safe(growth_pressure: float, defense_pressure: float) -> float:
    if defense_pressure < 0.35:
        return growth_pressure
    return min(growth_pressure, max(0.05, 1.0 - defense_pressure) * 0.45)


def _defense_pressure(command: BrainCommand) -> float:
    frame = command.environment_frame or {}
    pressures = frame.get("pressures") if isinstance(frame.get("pressures"), dict) else {}
    return max(
        _goal_weight(command.goal, "military"),
        _float(command.fronts.get("max_threat", 0.0), 0.0),
        _float(pressures.get("defense", 0.0), 0.0),
        1.0 if command.strategic_flags.get("need_defense") else 0.0,
    )


def _command_semantic_features(record: Dict[str, Any],
                               command: BrainCommand,
                               role: str) -> List[float]:
    """Tokenize LLM/government orders into learnable tensor features."""
    text = _semantic_text(record, command, role)
    return [
        1.0 if _has_any(text, ("settle", "settler", "found city", "frontier", "expand", "city count")) else 0.0,
        1.0 if _has_any(text, ("road", "connect", "irrigation", "mine", "improve", "worker")) else 0.0,
        1.0 if _has_any(text, ("scout", "explore", "map", "recon", "probe")) else 0.0,
        1.0 if _has_any(text, ("defend", "defense", "threat", "hostile", "screen", "fortify", "military")) else 0.0,
        1.0 if _has_any(text, (
            "science", "research", "tech", "library", "pottery", "currency",
            "wonder", "pyramids", "colossus",
        )) else 0.0,
        1.0 if _has_any(text, ("diplomacy", "treaty", "trust", "stance", "relation", "rival")) else 0.0,
        1.0 if _has_any(text, ("economy", "gold", "tax", "trade", "marketplace", "coinage")) else 0.0,
    ]


def _actor_identity_features(record: Dict[str, Any],
                             ctrl_type: str) -> List[float]:
    """Expose actor identity without choosing the action in code."""
    text = _actor_text(record, ctrl_type)
    has_identity = 1.0 if text else 0.0
    return [
        has_identity,
        1.0 if _has_any(text, ("settler", "settlers", "founder")) else 0.0,
        1.0 if _has_any(text, ("worker", "workers", "engineer", "engineers")) else 0.0,
        1.0 if _has_any(text, ("explorer", "scout")) else 0.0,
        1.0 if _has_any(text, ("warrior", "phalanx", "legion", "archer", "musketeer", "rifleman", "cavalry", "knight")) else 0.0,
        1.0 if _has_any(text, ("diplomat", "spy", "envoy")) else 0.0,
        1.0 if _has_any(text, ("trireme", "boat", "ship", "transport", "caravan")) else 0.0,
    ]


def _action_semantic_features(record: Dict[str, Any],
                              command: BrainCommand,
                              role: str,
                              ctrl_type: str,
                              action_name: str,
                              category: str) -> List[float]:
    norm = _normalize(action_name)
    frame = command.environment_frame or record.get("environment_frame") or {}
    directives = _role_tensor_directives(frame, role)
    return [
        command_action_alignment(command, category),
        _matches_focus(norm, command.goal.get("build_focus")),
        _matches_focus(norm, command.goal.get("tech_focus")),
        _matches_tensor_directive(norm, directives),
        1.0 if category == "settlement" else 0.0,
        1.0 if category == "infrastructure" else 0.0,
        1.0 if category == "exploration" else 0.0,
        1.0 if category in {"defense", "city_military"} else 0.0,
        1.0 if ctrl_type == "city" and any(k in norm for k in ("settlers", "workers")) else 0.0,
        1.0 if ctrl_type == "city" and any(k in norm for k in ("granary", "aqueduct", "harbor")) else 0.0,
        1.0 if ctrl_type == "city" and any(k in norm for k in (
            "marketplace", "library", "temple", "pyramids", "colossus",
            "great library", "hanging gardens", "oracle", "wonder",
        )) else 0.0,
        1.0 if ctrl_type == "city" and any(k in norm for k in ("warriors", "phalanx", "barracks", "walls")) else 0.0,
        1.0 if category == "research" else 0.0,
        1.0 if category == "diplomacy" else 0.0,
        1.0 if any(k in norm for k in ("wait", "idle", "sentry", "no orders", "keep activity")) else 0.0,
        1.0 if _potentially_wasteful(record, norm, command, ctrl_type, category) else 0.0,
    ]


def _role_tensor_directives(frame: Dict[str, Any], role: str) -> List[str]:
    directives = frame.get("tensor_directives") if isinstance(frame, dict) else {}
    if not isinstance(directives, dict):
        return []
    values = directives.get(role) or []
    if isinstance(values, str):
        return [values]
    return [str(v) for v in values if v]


def _matches_focus(norm_action: str, focus: Any) -> float:
    if not isinstance(focus, list):
        return 0.0
    for item in focus:
        terms = [part for part in _normalize(str(item)).split() if len(part) > 2]
        if terms and all(term in norm_action for term in terms):
            return 1.0
    return 0.0


def _matches_tensor_directive(norm_action: str, directives: Sequence[str]) -> float:
    directive_text = " ".join(_normalize(d) for d in directives)
    if not directive_text:
        return 0.0
    checks = {
        "found city if legal": "build city" in norm_action,
        "prefer settlers": "settlers" in norm_action,
        "prefer workers": "workers" in norm_action,
        "produce settlers": "settlers" in norm_action,
        "produce workers": "workers" in norm_action,
        "connect cities": any(k in norm_action for k in ("road", "railroad")),
        "scout": any(k in norm_action for k in ("move", "explore")),
        "improve best tile": any(k in norm_action for k in ("irrigation", "mine", "cultivate", "plant")),
        "prefer defenders": any(k in norm_action for k in ("warriors", "phalanx", "fortify", "sentry")),
        "prefer barracks or walls": any(k in norm_action for k in ("barracks", "walls")),
        "screen cities": any(k in norm_action for k in ("fortify", "sentry", "move")),
        "preserve growth": any(k in norm_action for k in ("granary", "settlers", "workers")),
        "growth incubation": any(k in norm_action for k in ("granary", "warriors", "phalanx")),
        "recover third city timing": "settlers" in norm_action,
        "keep settler queue until city3": "settlers" in norm_action,
        "queue fourth settler before wonder": "settlers" in norm_action,
        "fourth city before compounding": "settlers" in norm_action,
        "do not flip to warriors without real threat": not any(
            k in norm_action for k in ("warriors", "barracks", "phalanx", "walls")
        ),
        "settle third city": "build city" in norm_action or "move" in norm_action,
        "settle fourth city": "build city" in norm_action or "move" in norm_action,
        "fourth city before wonder": any(k in norm_action for k in ("settlers", "workers")),
        "avoid premature wonder": not any(k in norm_action for k in ("pyramids", "colossus", "wonder")),
        "start wonder after expansion floor": any(k in norm_action for k in ("pyramids", "colossus", "wonder")),
        "defense interrupts wonder": any(k in norm_action for k in ("warriors", "phalanx", "barracks", "walls")),
        "avoid barracks without threat": "barracks" not in norm_action,
        "low commitment": any(k in norm_action for k in ("warriors", "phalanx")),
        "avoid tile micro": not (
            norm_action.startswith("city work ")
            or norm_action.startswith("city unwork ")
            or norm_action.startswith("city change specialist ")
        ),
        "avoid coinage": "coinage" not in norm_action,
    }
    return 1.0 if any(name in directive_text and ok for name, ok in checks.items()) else 0.0


def _potentially_wasteful(record: Dict[str, Any],
                         norm_action: str,
                         command: BrainCommand,
                         ctrl_type: str,
                         category: str) -> bool:
    actor_context = record.get("actor_context") if isinstance(record.get("actor_context"), dict) else {}
    city_size = _float(
        actor_context.get("size", actor_context.get("population", 999.0)),
        999.0,
    )
    if "coinage" in norm_action and _goal_weight(command.goal, "expansion") >= 0.35:
        return True
    actor_text = _actor_text(record, ctrl_type)
    blocked = actor_context.get("blocked_reasons")
    if not isinstance(blocked, dict):
        safety = record.get("city_action_safety")
        blocked = safety.get("blocked_reasons") if isinstance(safety, dict) else {}
    blocked = blocked if isinstance(blocked, dict) else {}
    if (
        (norm_action.startswith("city work ") or norm_action.startswith("city unwork "))
        and _float(blocked.get("tile_micro"), 0.0) > 0.0
    ):
        return True
    if "keep activity" in norm_action and "settler" in actor_text and _goal_weight(command.goal, "expansion") >= 0.30:
        return True
    if "settler" in actor_text and category == "infrastructure":
        return True
    if city_size <= 1.0 and category == "city_growth" and any(k in norm_action for k in ("settlers", "workers")):
        return True
    if (
        _growth_incubation_context(record)
        and any(k in norm_action for k in ("warriors", "phalanx"))
        and _defense_pressure(command) < 0.35
    ):
        return False
    if category == "city_military" and _goal_weight(command.goal, "military") < 0.20:
        return True
    if category in {"settlement", "city_growth", "exploration"} and _defense_pressure(command) >= 0.55:
        return True
    if category == "diplomacy" and command.strategic_flags.get("need_defense"):
        return True
    return False


def _action_hash_key(record: Dict[str, Any],
                     action_name: str,
                     feature_variant: str) -> str:
    if str(feature_variant or "v1") not in {"route_v2", "actor_route_v2"}:
        return str(action_name)
    actor_context = (
        record.get("actor_context")
        if isinstance(record.get("actor_context"), dict)
        else {}
    )
    position = actor_context.get("unit_position")
    if isinstance(position, dict):
        x = position.get("x")
        y = position.get("y")
    else:
        x = actor_context.get("x")
        y = actor_context.get("y")
    return "|".join(
        str(value)
        for value in (
            action_name,
            actor_context.get("unit_name") or actor_context.get("unit_type") or "",
            x if x is not None else "",
            y if y is not None else "",
            actor_context.get("city_count", ""),
        )
    )


def _route_executor_features(record: Dict[str, Any], action_name: str) -> List[float]:
    norm = _normalize(action_name)
    direction_terms = (
        "northwest",
        "north",
        "northeast",
        "west",
        "east",
        "southwest",
        "south",
        "southeast",
    )
    directions = [1.0 if f"move {term}" in norm else 0.0 for term in direction_terms]
    actor_context = (
        record.get("actor_context")
        if isinstance(record.get("actor_context"), dict)
        else {}
    )
    position = actor_context.get("unit_position")
    if isinstance(position, dict):
        x = _float(position.get("x"), 0.0)
        y = _float(position.get("y"), 0.0)
    else:
        x = _float(actor_context.get("x"), 0.0)
        y = _float(actor_context.get("y"), 0.0)
    city_count = _float(actor_context.get("city_count"), 0.0)
    directions.extend([
        max(0.0, min(1.0, x / 100.0)),
        max(0.0, min(1.0, y / 100.0)),
        float(int(abs(x)) % 2),
        float(int(abs(y)) % 2),
        max(0.0, min(1.0, city_count / 10.0)),
    ])
    return directions


def _economy_action_features(action_name: str, command: BrainCommand) -> List[float]:
    norm = _normalize(action_name)
    build_focus = command.goal.get("build_focus")
    first_focus = ""
    if isinstance(build_focus, list) and build_focus:
        first_focus = _normalize(str(build_focus[0]))
    first_terms = [part for part in first_focus.split() if len(part) > 2]
    is_first = bool(first_terms) and all(term in norm for term in first_terms)
    is_wonder = any(k in norm for k in (
        "pyramids",
        "colossus",
        "great library",
        "hanging gardens",
        "oracle",
        "wonder",
    ))
    return [
        1.0 if is_first else 0.0,
        1.0 if is_wonder else 0.0,
        1.0 if "marketplace" in norm else 0.0,
        1.0 if "library" in norm else 0.0,
        1.0 if "coinage" in norm else 0.0,
    ]


def _city_micro_action_features(record: Dict[str, Any], action_name: str) -> List[float]:
    norm = _normalize(action_name)
    actor_context = (
        record.get("actor_context")
        if isinstance(record.get("actor_context"), dict)
        else {}
    )
    blocked = actor_context.get("blocked_reasons")
    if not isinstance(blocked, dict):
        safety = record.get("city_action_safety")
        blocked = safety.get("blocked_reasons") if isinstance(safety, dict) else {}
    blocked = blocked if isinstance(blocked, dict) else {}
    plan = actor_context.get("city_plan") if isinstance(actor_context.get("city_plan"), dict) else {}
    size = _float(actor_context.get("size", actor_context.get("population", 999.0)), 999.0)
    current = _normalize(actor_context.get("current_production"))
    return [
        1.0 if norm.startswith("city work ") or norm.startswith("city unwork ") else 0.0,
        1.0 if size <= 1.0 else 0.0,
        1.0 if _normalize(plan.get("focus")) in {"growth_incubation", "growth incubation"} else 0.0,
        1.0 if _float(blocked.get("tile_micro"), 0.0) > 0.0 else 0.0,
        1.0 if _float(blocked.get("population_risk"), 0.0) > 0.0 else 0.0,
        1.0 if any(k in current for k in ("warrior", "phalanx")) else 0.0,
        1.0 if "produce warriors" in norm or "produce phalanx" in norm else 0.0,
        1.0 if "produce settlers" in norm or "produce workers" in norm else 0.0,
    ]


def _city_timing_action_features(record: Dict[str, Any], action_name: str) -> List[float]:
    norm = _normalize(action_name)
    actor_context = (
        record.get("actor_context")
        if isinstance(record.get("actor_context"), dict)
        else {}
    )
    blocked = actor_context.get("blocked_reasons")
    if not isinstance(blocked, dict):
        safety = record.get("city_action_safety")
        blocked = safety.get("blocked_reasons") if isinstance(safety, dict) else {}
    blocked = blocked if isinstance(blocked, dict) else {}
    plan = actor_context.get("city_plan") if isinstance(actor_context.get("city_plan"), dict) else {}
    city_count = _float(actor_context.get("city_count"), -1.0)
    size = _float(actor_context.get("size", actor_context.get("population", 999.0)), 999.0)
    current = _normalize(
        actor_context.get("effective_production")
        or actor_context.get("current_production")
        or actor_context.get("remembered_production")
    )
    population_blocked = max(
        _float(blocked.get("population_risk"), 0.0),
        1.0 if actor_context.get("current_production_population_cost") else 0.0,
    )
    return [
        1.0 if city_count >= 0 else 0.0,
        max(0.0, min(1.0, city_count / 10.0)) if city_count >= 0 else 0.0,
        1.0 if 0 <= city_count < 3 else 0.0,
        1.0 if 0 <= city_count < 4 else 0.0,
        1.0 if size <= 1.0 else 0.0,
        1.0 if actor_context.get("growth_blocked") else 0.0,
        1.0 if population_blocked > 0.0 else 0.0,
        1.0 if _normalize(plan.get("focus")) in {"growth_incubation", "growth incubation"} else 0.0,
        1.0 if any(k in current for k in ("warrior", "phalanx")) else 0.0,
        1.0 if any(k in current for k in ("settler", "worker")) else 0.0,
        1.0 if "produce settlers" in norm or "produce workers" in norm else 0.0,
        1.0 if "produce warriors" in norm or "produce phalanx" in norm else 0.0,
        1.0 if "produce barracks" in norm or "produce walls" in norm else 0.0,
        1.0 if "produce granary" in norm or "produce aqueduct" in norm else 0.0,
        1.0 if "produce coinage" in norm else 0.0,
    ]


def _pipeline_action_features(record: Dict[str, Any], action_name: str) -> List[float]:
    """Expose expansion-pipeline state without hard-coding the selected action."""
    norm = _normalize(action_name)
    actor_context = (
        record.get("actor_context")
        if isinstance(record.get("actor_context"), dict)
        else {}
    )
    frame = (
        record.get("environment_frame")
        if isinstance(record.get("environment_frame"), dict)
        else {}
    )
    facts = frame.get("facts") if isinstance(frame.get("facts"), dict) else {}
    city_count = _float(actor_context.get("city_count", facts.get("cities", 0.0)), 0.0)
    floor = _float(
        actor_context.get("target_city_floor", facts.get("target_city_floor", 5.0)),
        5.0,
    )
    in_flight = _float(
        actor_context.get(
            "in_flight_settlers",
            facts.get("in_flight_settlers", facts.get("settlers_in_flight", 0.0)),
        ),
        0.0,
    )
    queued = _float(
        actor_context.get(
            "settler_queue_count",
            facts.get("settler_queue_count", facts.get("settlers_in_queue", 0.0)),
        ),
        0.0,
    )
    gold_for_buy = bool(
        actor_context.get("gold_for_buy")
        or actor_context.get("can_buy_settler")
        or facts.get("gold_for_buy")
        or facts.get("can_buy_settler")
    )
    target = _target_position(actor_context)
    current = _current_position(actor_context)
    distance = _distance(current, target)
    after = _position_after_action(current, norm)
    after_distance = _distance(after, target)
    has_target = target is not None and current is not None
    moving = norm.startswith("move ")
    toward = bool(has_target and moving and after_distance is not None and distance is not None and after_distance < distance)
    away = bool(has_target and moving and after_distance is not None and distance is not None and after_distance > distance)
    return [
        max(0.0, min(1.0, in_flight / 4.0)),
        max(0.0, min(1.0, queued / 4.0)),
        max(0.0, min(1.0, (floor - city_count) / 5.0)),
        1.0 if gold_for_buy else 0.0,
        1.0 if has_target else 0.0,
        max(0.0, min(1.0, (distance or 0.0) / 20.0)) if has_target else 0.0,
        1.0 if toward else 0.0,
        1.0 if away else 0.0,
        1.0 if _reverses_last_move(actor_context, norm) else 0.0,
        1.0 if "build city" in norm and bool(actor_context.get("at_target_site", distance is not None and distance <= 1.0)) else 0.0,
    ]


def _growth_incubation_context(record: Dict[str, Any]) -> bool:
    actor_context = record.get("actor_context")
    if not isinstance(actor_context, dict):
        return False
    plan = actor_context.get("city_plan")
    return (
        bool(actor_context.get("growth_blocked"))
        and isinstance(plan, dict)
        and str(plan.get("focus")) == "growth_incubation"
    )


def _normalize(text: str) -> str:
    return str(text or "").lower().replace("_", " ").replace("-", " ")


def _semantic_text(record: Dict[str, Any],
                   command: BrainCommand,
                   role: str) -> str:
    chunks: List[Any] = [
        role,
        command.notes,
        command.goal.get("notes") if isinstance(command.goal, dict) else "",
        command.goal.get("build_focus") if isinstance(command.goal, dict) else "",
        command.goal.get("tech_focus") if isinstance(command.goal, dict) else "",
        command.environment_frame,
        command.government_context,
        command.agent_state,
        record.get("strategy_directive"),
        record.get("opening_plan"),
        record.get("government_plan"),
        record.get("tensor_task_board"),
        record.get("subagent_reports"),
        record.get("actor_context"),
    ]
    return _normalize(_flatten_text(chunks, max_chars=8000))


def _actor_text(record: Dict[str, Any], ctrl_type: str) -> str:
    chunks: List[Any] = [ctrl_type, record.get("reason")]
    actor_context = record.get("actor_context")
    if isinstance(actor_context, dict):
        chunks.extend([
            actor_context.get("actor_kind"),
            actor_context.get("unit_name"),
            actor_context.get("unit_type"),
            actor_context.get("name"),
            actor_context.get("current_production"),
            actor_context.get("city_maturity"),
            actor_context.get("city_health"),
            actor_context.get("recommended_options"),
            actor_context.get("growth_block_reason"),
            actor_context.get("blocked_reasons"),
        ])
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        chunks.extend([metadata.get("unit_name"), metadata.get("actor_kind")])
    return _normalize(_flatten_text(chunks, max_chars=1200))


def _current_position(actor_context: Dict[str, Any]) -> tuple[float, float] | None:
    position = actor_context.get("unit_position")
    if isinstance(position, dict):
        x = position.get("x")
        y = position.get("y")
    else:
        x = actor_context.get("x")
        y = actor_context.get("y")
    if x is None or y is None:
        return None
    return (_float(x, 0.0), _float(y, 0.0))


def _target_position(actor_context: Dict[str, Any]) -> tuple[float, float] | None:
    target = actor_context.get("target_position")
    if isinstance(target, dict):
        x = target.get("x")
        y = target.get("y")
    else:
        x = actor_context.get("target_x")
        y = actor_context.get("target_y")
    if x is None or y is None:
        return None
    return (_float(x, 0.0), _float(y, 0.0))


def _distance(a: tuple[float, float] | None,
              b: tuple[float, float] | None) -> float | None:
    if a is None or b is None:
        return None
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _position_after_action(position: tuple[float, float] | None,
                           norm_action: str) -> tuple[float, float] | None:
    if position is None or not norm_action.startswith("move "):
        return position
    x, y = position
    dx, dy = _move_delta(norm_action)
    return (x + dx, y + dy)


def _reverses_last_move(actor_context: Dict[str, Any], norm_action: str) -> bool:
    if not norm_action.startswith("move "):
        return False
    last = _normalize(actor_context.get("last_move") or actor_context.get("previous_move"))
    if not last.startswith("move "):
        return False
    dx, dy = _move_delta(norm_action)
    last_dx, last_dy = _move_delta(last)
    return (dx, dy) != (0.0, 0.0) and (dx, dy) == (-last_dx, -last_dy)


def _move_delta(norm_action: str) -> tuple[float, float]:
    if "northwest" in norm_action:
        return (-1.0, -1.0)
    if "northeast" in norm_action:
        return (1.0, -1.0)
    if "southwest" in norm_action:
        return (-1.0, 1.0)
    if "southeast" in norm_action:
        return (1.0, 1.0)
    if "north" in norm_action:
        return (0.0, -1.0)
    if "south" in norm_action:
        return (0.0, 1.0)
    if "west" in norm_action:
        return (-1.0, 0.0)
    if "east" in norm_action:
        return (1.0, 0.0)
    return (0.0, 0.0)


def _flatten_text(value: Any, *, max_chars: int) -> str:
    parts: List[str] = []

    def visit(item: Any) -> None:
        if len(" ".join(parts)) >= max_chars:
            return
        if item is None:
            return
        if isinstance(item, dict):
            for key, child in list(item.items())[:24]:
                parts.append(str(key))
                visit(child)
            return
        if isinstance(item, (list, tuple, set)):
            for child in list(item)[:32]:
                visit(child)
            return
        parts.append(str(item))

    visit(value)
    text = " ".join(parts)
    return text[:max_chars]


def _has_any(text: str, terms: Sequence[str]) -> bool:
    return any(term in text for term in terms)


def hierarchy_summary(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    examples = records_to_commanded_examples(records)
    if not examples:
        return {"examples": 0}
    return {
        "examples": len(examples),
        "sources": _counts(ex.source for ex in examples),
        "roles": _counts(ex.role for ex in examples),
        "ctrl_types": _counts(ex.ctrl_type for ex in examples),
        "action_categories": _counts(ex.action_category for ex in examples),
        "mean_alignment": sum(ex.alignment_score for ex in examples) / len(examples),
    }


def _goal_weight(goal: Dict[str, Any], name: str) -> float:
    return _float(goal.get(name, goal.get(f"{name}_weight", 0.25)), 0.25)


def _one_hot(value: str, order: Sequence[str]) -> List[float]:
    idx = order.index(value) if value in order else len(order) - 1
    return [1.0 if i == idx else 0.0 for i in range(len(order))]


def _bucket01(text: str) -> float:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) % 4096) / 4095.0


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _counts(values: Iterable[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return out
