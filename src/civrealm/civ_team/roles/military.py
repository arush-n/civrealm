"""Military: combat units. Pluggable NN policy via `policy.act_unit(ctx, actor_id, legal)`."""
from typing import Any, List, Mapping

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.agent_bridge import record_tensor_context
from civrealm.civ_team.interaction import (
    ActionDecision,
    DecisionSource,
    coerce_decision,
    proposal_from_decision,
)
from civrealm.civ_team.roles.base import (
    BaseRole, RoleContext, action_source_allowed, legal_actions_for,
    unit_name_from_ctx,
)
from civrealm.civ_team.roles.movement import suppress_repeated_unit_move
from civrealm.civ_team.roles.executors.focused import classify_military_tensor_agent
from civrealm.civ_team.roles.spatial_memory import unit_position_metadata
from civrealm.civ_team.strategy.task_board import tasks_for_tensor_agent


MILITARY_KEYWORDS = (
    "warrior", "phalanx", "legion", "horsemen", "chariot", "archers",
    "catapult", "knights", "pikemen", "musketeers", "riflemen",
    "cannon", "cavalry", "dragoons", "artillery", "tank", "mech", "marines",
)


class MilitaryRole(BaseRole):
    name = "military"
    base_priority = 1.2
    handles_ctrl_types = ["unit"]

    def __init__(self, policy=None):
        self.policy = policy

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("unit", {})
        enemies = _visible_enemy_units(ctx)
        proposals: List[Proposal] = []
        for actor_id, actions in avail.items():
            if ("unit", actor_id) in ctx.already_planned_actors:
                continue
            uname = unit_name_from_ctx(ctx, actor_id) or ""
            if not any(kw in uname for kw in MILITARY_KEYWORDS):
                continue
            legal = legal_actions_for(ctx, "unit", actor_id, actions)
            legal = suppress_repeated_unit_move(ctx, actor_id, legal)
            if not legal:
                continue
            front_threat = float((ctx.blackboard.fronts or {}).get("max_threat", 0.0))
            active_defense_task = _has_active_field_defense_task(ctx)
            if not enemies and front_threat < 0.35 and not active_defense_task:
                defensive = _defensive_posture_actions(legal)
                if not defensive:
                    ctx.blackboard.bump("military.no_threat.suppressed_movement")
                    continue
                legal = defensive
            urgency = max(0.6 if enemies else 0.1, 0.2 + 0.5 * front_threat)
            decision = self._choose(ctx, actor_id, uname, legal)
            proposal = proposal_from_decision(
                role_name=self.name,
                ctrl_type="unit",
                actor_id=actor_id,
                decision=decision,
                urgency=urgency,
                reason=f"military {uname}",
            )
            if proposal is not None:
                proposals.append(proposal)
        return proposals

    def _choose(self, ctx, actor_id, uname, legal) -> ActionDecision:
        tensor_agent = classify_military_tensor_agent(uname, legal)
        tensor_tasks = tasks_for_tensor_agent(ctx.blackboard, tensor_agent.name)
        ctx.blackboard.bump(f"tensor_agent.considered.{tensor_agent.name}")
        if self.policy is not None:
            try:
                bridge = record_tensor_context(ctx, self.name, actor_id, legal)
                out = self.policy.act_unit(ctx, actor_id, legal)
                metadata = {"unit_name": uname, "bridge": bridge, "tensor_tasks": tensor_tasks[:3]}
                metadata.update(unit_position_metadata(ctx, actor_id))
                metadata.update(tensor_agent.metadata())
                decision = coerce_decision(
                    out,
                    legal,
                    DecisionSource.TENSOR_POLICY,
                    default_score=0.8,
                    reason=f"{tensor_agent.name} policy {uname}",
                    metadata=metadata,
                )
                if decision.action_name is not None:
                    return decision
                ctx.blackboard.bump("fallback.invalid_tensor")
                ctx.blackboard.log_event(
                    f"military policy invalid action: {out!r}"
                )
            except Exception as exc:
                ctx.blackboard.bump("fallback.invalid_tensor")
                ctx.blackboard.log_event(f"military policy failed: {exc!r}")
        if not action_source_allowed(ctx, DecisionSource.HEURISTIC):
            return ActionDecision(
                None,
                0.0,
                DecisionSource.HEURISTIC,
                reason="heuristic military proposal disabled by source governance",
                metadata={"unit_name": uname, **tensor_agent.metadata()},
            )
        for key in ("attack", "bombard"):
            for a in legal:
                if key in _norm(a):
                    return ActionDecision(
                        a,
                        0.7,
                        DecisionSource.HEURISTIC,
                        reason=f"military heuristic={key}",
                        metadata={"unit_name": uname, **tensor_agent.metadata()},
                    )
        for key in ("fortify", "sentry"):
            for a in legal:
                if key in _norm(a):
                    return ActionDecision(
                        a,
                        0.4,
                        DecisionSource.HEURISTIC,
                        reason=f"military heuristic={key}",
                        metadata={"unit_name": uname, **tensor_agent.metadata()},
                    )
        for a in legal:
            if _norm(a).startswith(("goto", "move")):
                return ActionDecision(
                    a,
                    0.3,
                    DecisionSource.HEURISTIC,
                    reason="military movement fallback",
                    metadata={"unit_name": uname, **tensor_agent.metadata()},
                )
        return ActionDecision(
            legal[0],
            0.2,
            DecisionSource.HEURISTIC,
            reason="military fallback",
            metadata={"unit_name": uname, **tensor_agent.metadata()},
        )


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")


def _defensive_posture_actions(legal: List[str]) -> List[str]:
    return [
        action
        for action in legal
        if any(token in _norm(action) for token in ("fortify", "sentry", "hold"))
    ]


def _has_active_field_defense_task(ctx: RoleContext) -> bool:
    for task in tasks_for_tensor_agent(ctx.blackboard, "field_defense_executor"):
        try:
            if float(task.get("priority", 0.0)) >= 0.35:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _visible_enemy_units(ctx: RoleContext) -> Any:
    llm_enemies = ((ctx.info or {}).get("llm_info") or {}).get("others_unit") or {}
    if llm_enemies:
        return llm_enemies
    obs = ctx.observation if isinstance(ctx.observation, Mapping) else {}
    return obs.get("others_unit") or {}
