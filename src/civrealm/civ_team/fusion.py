"""Math-backed proposal fusion for LLM, tensor, and heuristic decisions.

The arbiter still emits one legal Freeciv action. This module adds a compact
SayCan-style score beside the existing priority formula so language intent,
policy affordance, opponent belief, safety, and compute cost all meet at the
same proposal boundary.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Tuple


ROLE_GOAL_AXES: Dict[str, Dict[str, float]] = {
    "military": {"military_weight": 1.0, "expansion_weight": 0.15},
    "engineer": {"expansion_weight": 0.9, "tech_weight": 0.1},
    "governor": {"expansion_weight": 0.65, "tech_weight": 0.35},
    "diplomat": {"diplomacy_weight": 1.0, "military_weight": 0.15},
    "science": {"tech_weight": 1.0},
    "economy": {"tech_weight": 0.25, "military_weight": 0.15},
    "utility": {},
    "strategist": {},
}

SOURCE_RELIABILITY: Dict[str, float] = {
    "tensor_policy": 0.75,
    "heuristic": 0.60,
    "llm": 0.55,
    "utility": 0.30,
    "unknown": 0.20,
}

SOURCE_COMPUTE_COST: Dict[str, float] = {
    "llm": 1.00,
    "tensor_policy": 0.15,
    "heuristic": 0.05,
    "utility": 0.00,
    "unknown": 0.05,
}


@dataclass(frozen=True)
class FusionWeights:
    """Weights for the proposal utility model.

    F(p | s) =
        w_aff * log(eps + affordance(p))
      + w_goal * goal_alignment(p, g)
      + w_safe * safety(p, B)
      + w_rel * relation_term(p, B)
      + w_coord * coordination(p, B)
      + w_src * source_reliability(source)
      + w_urg * urgency
      - w_cost * compute_cost(source)
    """

    affordance: float = 0.80
    goal: float = 0.70
    safety: float = 0.65
    relation: float = 0.45
    coordination: float = 1.50
    source: float = 0.30
    urgency: float = 0.35
    compute_cost: float = 0.20
    eps: float = 1e-4


@dataclass
class FusionBreakdown:
    affordance_log: float = 0.0
    goal_alignment: float = 0.0
    safety: float = 0.0
    relation: float = 0.0
    coordination: float = 0.0
    source_reliability: float = 0.0
    urgency: float = 0.0
    compute_cost: float = 0.0
    total: float = 0.0
    tags: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "affordance_log": self.affordance_log,
            "goal_alignment": self.goal_alignment,
            "safety": self.safety,
            "relation": self.relation,
            "coordination": self.coordination,
            "source_reliability": self.source_reliability,
            "urgency": self.urgency,
            "compute_cost": self.compute_cost,
            "total": self.total,
            "tags": dict(self.tags),
        }


class ProposalFusionScorer:
    """Score a Proposal using grounded, low-compute shared state."""

    def __init__(self,
                 weights: FusionWeights | None = None,
                 source_reliability: Mapping[str, float] | None = None,
                 source_compute_cost: Mapping[str, float] | None = None):
        self.weights = weights or FusionWeights()
        self.source_reliability = dict(source_reliability or SOURCE_RELIABILITY)
        self.source_compute_cost = dict(source_compute_cost or SOURCE_COMPUTE_COST)

    def score(self, proposal: Any, blackboard: Any) -> Tuple[float, Dict[str, Any]]:
        breakdown = self.breakdown(proposal, blackboard)
        return breakdown.total, breakdown.as_dict()

    def annotate(self, proposal: Any, blackboard: Any) -> float:
        total, components = self.score(proposal, blackboard)
        proposal.extra["fusion_score"] = total
        proposal.extra["fusion"] = components
        return total

    def breakdown(self, proposal: Any, blackboard: Any) -> FusionBreakdown:
        w = self.weights
        extra = getattr(proposal, "extra", {}) or {}
        source = str(extra.get("source", "unknown"))
        affordance, affordance_tags = _effective_affordance(proposal, source)
        goal_alignment = _goal_alignment(getattr(proposal, "role_name", ""), blackboard)
        safety, safety_tags = _safety_score(proposal, blackboard)
        relation, relation_tags = _relation_score(proposal, blackboard)
        coordination, coordination_tags = _coordination_score(proposal, blackboard)
        reliability = _clip01(self.source_reliability.get(source, 0.20))
        compute_cost = max(0.0, self.source_compute_cost.get(source, 0.05))
        urgency = float(getattr(proposal, "urgency", 0.0) or 0.0)

        affordance_log = math.log(max(w.eps, w.eps + affordance))
        total = (
            w.affordance * affordance_log
            + w.goal * goal_alignment
            + w.safety * safety
            + w.relation * relation
            + w.coordination * coordination
            + w.source * reliability
            + w.urgency * urgency
            - w.compute_cost * compute_cost
        )
        tags = {"source": source}
        tags.update(affordance_tags)
        tags.update(safety_tags)
        tags.update(relation_tags)
        tags.update(coordination_tags)
        return FusionBreakdown(
            affordance_log=affordance_log,
            goal_alignment=goal_alignment,
            safety=safety,
            relation=relation,
            coordination=coordination,
            source_reliability=reliability,
            urgency=urgency,
            compute_cost=compute_cost,
            total=total,
            tags=tags,
        )


def _goal_alignment(role_name: str, blackboard: Any) -> float:
    goals = getattr(getattr(blackboard, "goals", None), "normalized", lambda: None)()
    if goals is None:
        return 0.0
    row = ROLE_GOAL_AXES.get(role_name, {})
    return sum(float(coef) * float(getattr(goals, axis, 0.0))
               for axis, coef in row.items())


def _safety_score(proposal: Any, blackboard: Any) -> Tuple[float, Dict[str, Any]]:
    action = _norm(getattr(proposal, "action_name", ""))
    role = str(getattr(proposal, "role_name", ""))
    extra = getattr(proposal, "extra", {}) or {}
    fronts = getattr(blackboard, "fronts", {}) or {}
    threat = _float(extra.get("target_threat", fronts.get("max_threat", 0.0)), 0.0)
    trust = _float(extra.get("target_trust", 0.5), 0.5)
    diplomacy_kind = str(extra.get("diplomacy_kind", ""))

    score = 0.5
    tags: Dict[str, Any] = {"safety_mode": "neutral"}
    if role == "diplomat":
        if diplomacy_kind in {"deescalation", "defensive"}:
            score += 0.25 + 0.15 * threat
            tags["safety_mode"] = "diplomatic_deescalation"
        elif diplomacy_kind in {"concession", "cooperation"} and threat >= 0.65 and trust < 0.65:
            score -= 0.45
            tags["safety_mode"] = "unsafe_unreciprocated_diplomacy"
        elif diplomacy_kind == "aggression":
            score += 0.20 if threat >= 0.70 else -0.35
            tags["safety_mode"] = "aggression_evidence_check"
    elif role == "military":
        if any(word in action for word in ("fortify", "sentry", "intercept")):
            score += 0.20 + 0.15 * threat
            tags["safety_mode"] = "defensive_posture"
        elif any(word in action for word in ("attack", "bombard", "declare war")):
            score += 0.25 if threat >= 0.65 else -0.15
            tags["safety_mode"] = "threat_gated_force"
    elif role in {"governor", "engineer"}:
        if threat >= 0.70 and any(word in action for word in ("barracks", "walls", "phalanx", "warriors")):
            score += 0.20
            tags["safety_mode"] = "defensive_build"
        elif threat >= 0.70 and any(word in action for word in ("settlers", "build city")):
            score -= 0.10
            tags["safety_mode"] = "expansion_under_threat"
    return _clip01(score), tags


def _relation_score(proposal: Any, blackboard: Any) -> Tuple[float, Dict[str, Any]]:
    relations = getattr(blackboard, "foreign_relations", {}) or {}
    fronts = getattr(blackboard, "fronts", {}) or {}
    extra = getattr(proposal, "extra", {}) or {}
    target = _safe_int(extra.get("target_player"), None)
    relation = relations.get(target) if target is not None else None

    if relation is not None:
        threat = _attr(relation, "threat", 0.0)
        trust = _attr(relation, "trust", 0.5)
        stance = _attr(relation, "stance", "unknown")
        kind = str(extra.get("diplomacy_kind", "neutral"))
        if kind in {"deescalation", "defensive"}:
            score = 0.55 + 0.25 * threat
        elif kind in {"cooperation", "concession"}:
            score = 0.35 + 0.45 * trust - 0.25 * threat
        elif kind == "aggression":
            score = 0.25 + 0.50 * threat - 0.20 * trust
        else:
            score = 0.50 + 0.20 * trust - 0.10 * threat
        return _clip01(score), {"target_stance": stance, "target_player": target}

    role = str(getattr(proposal, "role_name", ""))
    max_threat = _float(fronts.get("max_threat", 0.0), 0.0)
    if role == "military":
        return _clip01(0.45 + 0.35 * max_threat), {"front_threat": max_threat}
    if role in {"engineer", "governor"}:
        return _clip01(0.55 - 0.20 * max_threat), {"front_threat": max_threat}
    return 0.50, {"front_threat": max_threat}


def _coordination_score(proposal: Any, blackboard: Any) -> Tuple[float, Dict[str, Any]]:
    """Score whether a proposal satisfies current cross-agent shared pressure.

    This is intentionally not an action script. It only rewards a broad role
    when the blackboard already contains evidence that this role's focused
    executor is needed now.
    """

    role = str(getattr(proposal, "role_name", ""))
    extra = getattr(proposal, "extra", {}) or {}
    tensor_agent = str(extra.get("tensor_agent") or "")
    tasks = _role_tasks(blackboard, role)
    task_pressure = _task_pressure(tasks, tensor_agent)
    if role == "governor":
        territory_pressure = _governor_territory_pressure(blackboard)
        fourth_city_pressure = _fourth_city_governor_pressure(blackboard)
        health_pressure = _governor_city_health_pressure(blackboard)
        rollout_pressure = _rollout_coordination_pressure(
            blackboard, {"grow_city_output", "expand", "improve_territory"}
        )
        pressure = max(
            task_pressure,
            territory_pressure,
            fourth_city_pressure,
            health_pressure,
            rollout_pressure,
        )
        if pressure <= 0:
            return 0.0, {"coordination_mode": "governor_no_pressure"}
        return _clip01(pressure), {
            "coordination_mode": "governor_city_output",
            "coordination_task_pressure": round(task_pressure, 4),
            "coordination_territory_pressure": round(territory_pressure, 4),
            "coordination_fourth_city_pressure": round(fourth_city_pressure, 4),
            "coordination_city_health_pressure": round(health_pressure, 4),
            "coordination_rollout_pressure": round(rollout_pressure, 4),
        }
    if role == "engineer":
        territory_pressure = _engineer_territory_pressure(blackboard)
        rollout_pressure = _rollout_coordination_pressure(
            blackboard, {"expand", "improve_territory"}
        )
        economy_defer, economy_tags = _action_economy_engineer_defer(
            blackboard,
            tensor_agent,
        )
        if economy_defer >= 0.75:
            tags = {
                "coordination_mode": "engineer_deferred_by_action_economy",
                "coordination_task_pressure": round(task_pressure, 4),
                "coordination_territory_pressure": round(territory_pressure, 4),
                "coordination_rollout_pressure": round(rollout_pressure, 4),
                "coordination_action_economy_pressure": round(economy_defer, 4),
            }
            tags.update(economy_tags)
            return -min(0.90, economy_defer), tags
        governor_territory_pressure = _governor_territory_pressure(blackboard)
        fourth_city_pressure = _fourth_city_governor_pressure(blackboard)
        governor_pressure = max(
            governor_territory_pressure,
            fourth_city_pressure,
        )
        if (
            governor_pressure >= 0.75
            and tensor_agent not in {"settlement_executor"}
            and _city_output_surface_active(blackboard)
        ):
            return -min(0.85, governor_pressure), {
                "coordination_mode": "engineer_deferred_to_city_output",
                "coordination_task_pressure": round(task_pressure, 4),
                "coordination_territory_pressure": round(governor_territory_pressure, 4),
                "coordination_fourth_city_pressure": round(fourth_city_pressure, 4),
                "coordination_rollout_pressure": round(rollout_pressure, 4),
            }
        pressure = max(task_pressure, territory_pressure, rollout_pressure)
        return _clip11(pressure), {
            "coordination_mode": "engineer_territory_output",
            "coordination_task_pressure": round(task_pressure, 4),
            "coordination_territory_pressure": round(territory_pressure, 4),
            "coordination_rollout_pressure": round(rollout_pressure, 4),
        }
    if role == "military":
        rollout_pressure = _rollout_coordination_pressure(blackboard, {"defend"})
        pressure = max(task_pressure, rollout_pressure)
        return _clip11(pressure), {
            "coordination_mode": "military_security_output",
            "coordination_task_pressure": round(task_pressure, 4),
            "coordination_rollout_pressure": round(rollout_pressure, 4),
        }
    if not tasks:
        return 0.0, {"coordination_mode": "no_role_tasks"}
    return _clip11(task_pressure), {
        "coordination_mode": "role_task_pressure",
        "coordination_task_pressure": round(task_pressure, 4),
    }


def _role_tasks(blackboard: Any, role: str) -> list[Mapping[str, Any]]:
    board = getattr(blackboard, "tensor_task_board", {}) or {}
    tasks = board.get("tasks") or []
    return [
        task for task in tasks
        if isinstance(task, Mapping) and str(task.get("role") or "") == role
    ]


def _task_pressure(tasks: Iterable[Mapping[str, Any]], tensor_agent: str) -> float:
    matched: list[float] = []
    fallback: list[float] = []
    for task in tasks:
        priority = _float(task.get("priority", 0.0), 0.0)
        fallback.append(priority)
        if tensor_agent and str(task.get("tensor_agent") or "") == tensor_agent:
            matched.append(priority)
    if matched:
        return max(matched)
    return 0.75 * max(fallback, default=0.0)


def _governor_territory_pressure(blackboard: Any) -> float:
    territory = getattr(blackboard, "territory_plan", {}) or {}
    posture = str(territory.get("posture") or "")
    orders = territory.get("work_orders") or []
    values: list[float] = []
    for order in orders:
        if not isinstance(order, Mapping):
            continue
        name = str(order.get("order") or "")
        if name in {"ask_governor_for_settler_worker_output", "improve_food_and_growth_tiles"}:
            values.append(_float(order.get("priority", 0.0), 0.0))
    if posture == "create_settler_surface":
        values.append(0.72)
    return max(values, default=0.0)


def _fourth_city_governor_pressure(blackboard: Any) -> float:
    """Detect a fourth-city production bottleneck from shared state.

    This deliberately reads only blackboard facts and task-board intent. It
    does not choose a build item; it tells fusion to stop letting low-value
    worker/recon actions starve city-output decisions when the government and
    environment frame already agree that the next city is the bottleneck.
    """

    values: list[float] = []
    frame = getattr(blackboard, "environment_frame", {}) or {}
    if isinstance(frame, Mapping):
        facts = frame.get("facts") if isinstance(frame.get("facts"), Mapping) else {}
        pressures = frame.get("pressures") if isinstance(frame.get("pressures"), Mapping) else {}
        affordances = frame.get("affordances") if isinstance(frame.get("affordances"), Mapping) else {}
        directives = frame.get("tensor_directives") if isinstance(frame.get("tensor_directives"), Mapping) else {}
        cities = _blackboard_city_count(blackboard, facts)
        target = _safe_int(facts.get("target_city_floor"), None)
        expansion = _float(pressures.get("expansion", 0.0), 0.0)
        if cities is not None and target is not None and 3 <= cities < target and expansion >= 0.35:
            values.append(0.78)
            if affordances.get("can_choose_production"):
                values.append(0.88)
            governor_directives = " ".join(str(item) for item in directives.get("governor") or [])
            if "fourth" in governor_directives or "settler" in governor_directives:
                values.append(0.90)

    for task in _role_tasks(blackboard, "governor"):
        objective = str(task.get("objective") or "").lower()
        directive = str(task.get("directive") or "").lower()
        tensor_agent = str(task.get("tensor_agent") or "")
        priority = _float(task.get("priority", 0.0), 0.0)
        text = f"{objective} {directive}"
        if tensor_agent == "city_growth_executor" and (
            "fourth" in text
            or "target city floor" in text
        ):
            values.append(min(0.92, max(0.0, priority)))
    return max(values, default=0.0)


def _action_economy_engineer_defer(blackboard: Any,
                                   tensor_agent: str) -> Tuple[float, Dict[str, Any]]:
    plan = getattr(blackboard, "action_economy_plan", {}) or {}
    if not isinstance(plan, Mapping):
        return 0.0, {}
    exempt = {str(item) for item in plan.get("exempt_engineer_tensor_agents") or []}
    if tensor_agent in exempt:
        return 0.0, {
            "action_economy_mode": str(plan.get("mode") or ""),
            "action_economy_exempt": tensor_agent,
        }
    defer_agents = {str(item) for item in plan.get("defer_engineer_tensor_agents") or []}
    try:
        budget = int(plan.get("unit_micro_budget", 99) or 0)
    except (TypeError, ValueError):
        budget = 99
    pressure = _float(plan.get("pressure", 0.0), 0.0)
    if pressure < 0.75 or budget > 0:
        return 0.0, {
            "action_economy_mode": str(plan.get("mode") or ""),
            "action_economy_pressure": round(pressure, 4),
            "action_economy_unit_micro_budget": budget,
        }
    if defer_agents and tensor_agent not in defer_agents:
        return 0.0, {
            "action_economy_mode": str(plan.get("mode") or ""),
            "action_economy_pressure": round(pressure, 4),
            "action_economy_agent_allowed": tensor_agent,
        }
    return pressure, {
        "action_economy_mode": str(plan.get("mode") or ""),
        "action_economy_pressure": round(pressure, 4),
        "action_economy_unit_micro_budget": budget,
        "action_economy_reason": str(plan.get("reason") or ""),
    }


def _city_output_surface_active(blackboard: Any) -> bool:
    """Return true when deferring engineer work can reveal a governor action.

    A stale environment affordance can say production is generally possible even
    while the current live surface has no city/settler action. In that queue-wait
    state, deferring worker infrastructure only creates null turns.
    """
    plan = getattr(blackboard, "action_economy_plan", {}) or {}
    evidence = plan.get("evidence") if isinstance(plan, Mapping) else {}
    if isinstance(evidence, Mapping):
        city_actions = _safe_int(evidence.get("city_production_action_count"), 0) or 0
        settlement_actions = _safe_int(evidence.get("settlement_action_count"), 0) or 0
        if city_actions > 0 or settlement_actions > 0:
            return True
        if evidence.get("city_output_queue_wait"):
            return False
        if evidence.get("live_city_output_surface") is False:
            return False
    frame = getattr(blackboard, "environment_frame", {}) or {}
    if not frame:
        return True
    if not isinstance(frame, Mapping):
        return True
    affordances = (
        frame.get("affordances") if isinstance(frame.get("affordances"), Mapping)
        else {}
    )
    return bool(affordances.get("can_choose_production"))


def _blackboard_city_count(blackboard: Any, facts: Mapping[str, Any]) -> int | None:
    """Use the freshest advisor count when the env frame lags a just-built city."""
    values = [_safe_int(facts.get("cities"), None)]
    for state_name in ("territory_plan", "city_health_plan", "logistics_plan"):
        state = getattr(blackboard, state_name, {}) or {}
        if isinstance(state, Mapping):
            values.append(_safe_int(state.get("city_count"), None))
    plans = getattr(blackboard, "city_plans", {}) or {}
    if isinstance(plans, Mapping) and plans:
        values.append(len(plans))
    valid = [value for value in values if value is not None]
    return max(valid) if valid else None


def _engineer_territory_pressure(blackboard: Any) -> float:
    territory = getattr(blackboard, "territory_plan", {}) or {}
    posture = str(territory.get("posture") or "")
    if posture == "settle_frontier_now":
        return 0.90
    if posture == "connect_and_improve_core":
        return 0.72
    if posture == "scout_frontier":
        return 0.45
    return 0.0


def _governor_city_health_pressure(blackboard: Any) -> float:
    city_health = getattr(blackboard, "city_health_plan", {}) or {}
    status = str(city_health.get("status") or "")
    try:
        blockers = int(city_health.get("growth_blocker_count", 0) or 0)
    except (TypeError, ValueError):
        blockers = 0
    if status == "critical":
        return 0.80
    if status == "watch" or blockers > 0:
        return 0.55
    return 0.0


def _rollout_coordination_pressure(blackboard: Any, actions: set[str]) -> float:
    rollout = getattr(blackboard, "rollout_plan", {}) or {}
    best_action = str(rollout.get("best_action") or "")
    if best_action in actions:
        return 0.58
    values: list[float] = []
    for row in rollout.get("forecasts") or []:
        if not isinstance(row, Mapping):
            continue
        if str(row.get("action") or "") in actions:
            values.append(max(0.0, min(0.55, _float(row.get("value", 0.0), 0.0) * 0.08)))
    return max(values, default=0.0)


def _attr(obj: Any, key: str, default: Any) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _safe_int(value: Any, default: int | None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _clip11(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


def _effective_affordance(proposal: Any, source: str) -> Tuple[float, Dict[str, Any]]:
    """Return a bounded affordance for uncalibrated proposal scores.

    Tensor role scores are local action logits, not calibrated cross-role
    success probabilities. A small floor prevents valid model proposals from
    becoming impossible solely because another role's sigmoid is larger.
    """

    extra = getattr(proposal, "extra", {}) or {}
    raw = _clip01(getattr(proposal, "score", 0.0))
    floor = 0.0
    if source == "tensor_policy":
        floor = 0.20
    elif source == "llm":
        floor = 0.15
    elif extra.get("model_repair") or extra.get("repair_from_model_failure"):
        floor = 0.35
    return max(raw, floor), {
        "affordance_raw": round(raw, 4),
        "affordance_floor": floor,
    }


def _norm(text: Any) -> str:
    return str(text or "").lower().replace("_", " ")
