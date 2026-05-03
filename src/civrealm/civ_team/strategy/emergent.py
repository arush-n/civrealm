"""Memory-backed emergent strategy selection for LLM-side learning.

This is the LLM analogue of a lightweight policy learner. It does not update
model weights; instead it keeps outcome memory over named strategic directives
and uses contextual scoring plus UCB exploration to bias future GoalVectors.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from civrealm.civ_team.architecture.information_flow import InformationSignal
from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.strategy.environment_explainer import explain_environment


@dataclass(frozen=True)
class StrategyDirective:
    name: str
    thesis: str
    goal_weights: Dict[str, float]
    tech_focus: Tuple[str, ...]
    build_focus: Tuple[str, ...]
    tensor_directives: Dict[str, Tuple[str, ...]]
    llm_questions: Tuple[str, ...]
    risk: str

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["tech_focus"] = list(self.tech_focus)
        data["build_focus"] = list(self.build_focus)
        data["tensor_directives"] = {
            k: list(v) for k, v in self.tensor_directives.items()
        }
        data["llm_questions"] = list(self.llm_questions)
        return data


@dataclass
class StrategyEvolutionStore:
    outcomes: Dict[str, List[float]] = field(default_factory=dict)
    exploration: float = 0.30

    def record(self, strategy: str, reward: float) -> None:
        self.outcomes.setdefault(str(strategy), []).append(float(reward))

    def score_bonus(self, strategy: str) -> float:
        total = sum(len(values) for values in self.outcomes.values())
        plays = len(self.outcomes.get(strategy, []))
        if plays == 0:
            return self.exploration
        mean = sum(self.outcomes[strategy]) / max(plays, 1)
        ucb = math.sqrt(math.log(total + 1.0) / plays)
        return 0.12 * mean + self.exploration * ucb

    def snapshot(self) -> Dict[str, Any]:
        return {
            name: {
                "plays": len(values),
                "mean_reward": sum(values) / max(len(values), 1),
            }
            for name, values in sorted(self.outcomes.items())
        }


DEFAULT_DIRECTIVES: Tuple[StrategyDirective, ...] = (
    StrategyDirective(
        "expand_and_connect",
        "Prioritize city count, roads, workers, and safe map control.",
        {"expansion": 0.52, "military": 0.16, "tech": 0.20, "diplomacy": 0.12},
        ("Pottery", "The Wheel", "Currency"),
        ("Settlers", "Workers", "Granary"),
        {
            "engineer": ("found_city_if_legal", "connect_cities", "scout"),
            "governor": ("produce_settlers", "produce_workers"),
        },
        ("Where can expansion continue without exposing the capital?",),
        "greedy under enemy pressure",
    ),
    StrategyDirective(
        "secure_borders",
        "Convert production into deterrence before resuming greed.",
        {"expansion": 0.14, "military": 0.56, "tech": 0.18, "diplomacy": 0.12},
        ("Bronze Working", "Warrior Code", "The Wheel"),
        ("Warriors", "Barracks", "City Walls"),
        {
            "military": ("fortify_chokepoints", "screen_cities"),
            "governor": ("produce_defenders", "avoid_greedy_settlers"),
        },
        ("Which rival has credible attack pressure?",),
        "over-defending can stall economy",
    ),
    StrategyDirective(
        "compound_science",
        "Use a stable core to snowball research and economy.",
        {"expansion": 0.22, "military": 0.14, "tech": 0.48, "diplomacy": 0.16},
        ("Writing", "Currency", "Map Making", "Pottery"),
        ("Library", "Marketplace", "Granary"),
        {
            "governor": ("prefer_library_marketplace_granary",),
            "economy": ("favor_science_if_safe",),
        },
        ("Is the city base safe enough to delay extra defenders?",),
        "fragile if threat estimates are stale",
    ),
    StrategyDirective(
        "diplomatic_buffer",
        "Use contact, reciprocity, and cautious deals to buy time.",
        {"expansion": 0.22, "military": 0.20, "tech": 0.22, "diplomacy": 0.36},
        ("Writing", "Currency", "Map Making"),
        ("Marketplace", "Granary", "Settlers"),
        {
            "military": ("hold_border", "avoid_provocation"),
            "economy": ("avoid_war_economy_if_safe",),
        },
        ("Which deal improves safety without unilateral concessions?",),
        "small LLMs may over-trust weak relation evidence",
    ),
    StrategyDirective(
        "recover_and_consolidate",
        "Reduce entropy: finish core builds, avoid idle actions, restore tempo.",
        {"expansion": 0.24, "military": 0.24, "tech": 0.28, "diplomacy": 0.24},
        ("Pottery", "Currency", "Bronze Working"),
        ("Granary", "Workers", "Barracks"),
        {
            "engineer": ("avoid_idle_units", "improve_best_tile"),
            "governor": ("finish_high_value_builds",),
        },
        ("Which subsystem is wasting the most turns?",),
        "too generic if used for too long",
    ),
)


def emergent_strategy_context(info: Mapping[str, Any],
                              observation: Any,
                              blackboard: Any) -> Dict[str, Any]:
    frame = explain_environment(info, observation, blackboard)
    evolution = _evolution_from_memory(blackboard)
    directive, scores = select_strategy_directive(frame, evolution=evolution)
    context = {
        "environment": frame,
        "selected_directive": directive.to_dict(),
        "directive_scores": {k: round(v, 4) for k, v in sorted(scores.items())},
        "evolution": evolution.snapshot(),
        "learning_rule": "contextual_score + UCB(memory reward)",
    }
    turn = int(frame.get("turn", getattr(blackboard, "turn", 0)) or 0)
    if hasattr(blackboard, "set_shared_state"):
        blackboard.set_shared_state("strategy_directive", context, "strategist")
    if hasattr(blackboard, "write_memory"):
        blackboard.write_memory(
            "strategy.directive",
            f"turn:{turn}",
            context,
            "strategist",
            tags=["strategy", "directive", directive.name],
            allow_cross_writer=True,
        )
    if hasattr(blackboard, "publish_signal"):
        blackboard.publish_signal(InformationSignal(
            "brain.directive",
            "strategist",
            turn,
            context,
            provenance=("strategy_directive",),
            tags=("strategy", "directive", directive.name),
        ))
    return context


def select_strategy_directive(frame: Mapping[str, Any],
                              *,
                              evolution: Optional[StrategyEvolutionStore] = None,
                              directives: Sequence[StrategyDirective] = DEFAULT_DIRECTIVES
                              ) -> Tuple[StrategyDirective, Dict[str, float]]:
    scores: Dict[str, float] = {}
    for directive in directives:
        score = _context_score(directive.name, frame)
        if evolution is not None:
            score += evolution.score_bonus(directive.name)
        scores[directive.name] = score
    best = max(directives, key=lambda item: scores[item.name])
    return best, scores


def apply_directive_to_goal(goal: GoalVector,
                            directive: StrategyDirective,
                            *,
                            blend: float = 0.35) -> GoalVector:
    blend = max(0.0, min(1.0, blend))
    weights = directive.goal_weights
    merged = GoalVector(
        expansion_weight=_mix(goal.expansion_weight, weights.get("expansion", 0.25), blend),
        military_weight=_mix(goal.military_weight, weights.get("military", 0.25), blend),
        tech_weight=_mix(goal.tech_weight, weights.get("tech", 0.25), blend),
        diplomacy_weight=_mix(goal.diplomacy_weight, weights.get("diplomacy", 0.25), blend),
        primary_rival_player_id=goal.primary_rival_player_id,
        tech_focus=_merge(goal.tech_focus, directive.tech_focus),
        build_focus=_merge(goal.build_focus, directive.build_focus),
        stance=dict(goal.stance),
        notes=f"{goal.notes}; directive={directive.name}" if goal.notes else f"directive={directive.name}",
    )
    return merged.normalized()


def directive_by_name(name: str) -> Optional[StrategyDirective]:
    for directive in DEFAULT_DIRECTIVES:
        if directive.name == name:
            return directive
    return None


def current_strategy_name(blackboard: Any) -> Optional[str]:
    context = getattr(blackboard, "strategy_directive", {}) or {}
    selected = context.get("selected_directive") if isinstance(context, Mapping) else {}
    if isinstance(selected, Mapping) and selected.get("name"):
        return str(selected["name"])
    return None


def record_current_strategy_outcome(blackboard: Any,
                                    reward: float,
                                    *,
                                    turn: Optional[int] = None) -> None:
    name = current_strategy_name(blackboard)
    if name is None or not hasattr(blackboard, "write_memory"):
        return
    key = f"{name}:{turn if turn is not None else getattr(blackboard, 'turn', 0)}"
    blackboard.write_memory(
        "strategy.outcomes",
        key,
        {"strategy": name, "reward": float(reward)},
        "strategic_learner",
        tags=["strategy", "outcome", name],
        allow_cross_writer=True,
    )


def _context_score(name: str, frame: Mapping[str, Any]) -> float:
    facts = frame.get("facts") or {}
    pressures = frame.get("pressures") or {}
    affordances = frame.get("affordances") or {}
    phase = str(frame.get("phase", ""))
    score = 0.0
    if name == "expand_and_connect":
        score += pressures.get("expansion", 0.0) * 1.5
        score += 0.5 if pressures.get("defense", 0.0) < 0.45 else -0.7
        score += 0.3 if affordances.get("can_found_city") else 0.0
    elif name == "secure_borders":
        score += pressures.get("defense", 0.0) * 1.8
        score += 0.5 if phase == "crisis_defense" else 0.0
    elif name == "compound_science":
        score += pressures.get("science", 0.0) * 1.3
        score += 0.4 if facts.get("cities", 0) >= 2 else -0.2
        score += 0.3 if pressures.get("defense", 0.0) < 0.45 else -0.5
    elif name == "diplomatic_buffer":
        score += pressures.get("diplomacy", 0.0) * 1.2
        score += 0.5 if affordances.get("can_diplomacy") else 0.0
        score += 0.3 if facts.get("visible_players", 0) else -0.1
    elif name == "recover_and_consolidate":
        score += 0.4
        score += 0.4 if phase == "consolidation" else 0.0
        score += 0.2 if "no_major_immediate_risk" not in (frame.get("risks") or []) else 0.0
    return score


def _evolution_from_memory(blackboard: Any) -> StrategyEvolutionStore:
    store = StrategyEvolutionStore()
    memory = getattr(blackboard, "memory", None)
    if memory is None:
        return store
    for record in memory.query(namespace="strategy.outcomes", limit=128):
        value = record.value if isinstance(record.value, dict) else {}
        name = value.get("strategy")
        if name:
            store.record(str(name), _float(value.get("reward", 0.0), 0.0))
    return store


def _mix(old: float, new: float, blend: float) -> float:
    return (1.0 - blend) * old + blend * float(new)


def _merge(left: Sequence[Any], right: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for value in list(left or []) + list(right or []):
        text = str(value)
        if text and text not in out:
            out.append(text)
    return out


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
