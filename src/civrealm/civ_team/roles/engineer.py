"""Engineer/Explorer: settlers, workers, scouts, caravans."""
from typing import List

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
from civrealm.civ_team.roles.executors.focused import classify_engineer_tensor_agent
from civrealm.civ_team.roles.executors.unit_selection import (
    repair_engineer_task_alignment,
    task_driven_engineer_action,
)
from civrealm.civ_team.roles.spatial_memory import unit_route_context
from civrealm.civ_team.strategy.task_board import tasks_for_tensor_agent


ENGINEER_KEYWORDS = ("settlers", "workers", "engineers", "explorer", "scout", "caravan")


class EngineerRole(BaseRole):
    name = "engineer"
    base_priority = 0.9
    handles_ctrl_types = ["unit"]

    def __init__(self, policy=None):
        self.policy = policy

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("unit", {})
        proposals: List[Proposal] = []
        for actor_id, actions in avail.items():
            if ("unit", actor_id) in ctx.already_planned_actors:
                continue
            uname = unit_name_from_ctx(ctx, actor_id) or ""
            if not any(kw in uname for kw in ENGINEER_KEYWORDS):
                continue
            legal = legal_actions_for(ctx, "unit", actor_id, actions)
            legal = suppress_repeated_unit_move(ctx, actor_id, legal)
            if not legal:
                continue
            decision = self._choose(ctx, actor_id, uname, legal)
            proposal = proposal_from_decision(
                role_name=self.name,
                ctrl_type="unit",
                actor_id=actor_id,
                decision=decision,
                urgency=0.2 if "settlers" in uname else 0.05,
                reason=f"engineer {uname}",
            )
            if proposal is not None:
                proposals.append(proposal)
        return proposals

    def _choose(self, ctx, actor_id, uname, legal) -> ActionDecision:
        tensor_agent = classify_engineer_tensor_agent(uname, legal)
        tensor_tasks = tasks_for_tensor_agent(ctx.blackboard, tensor_agent.name)
        ctx.blackboard.bump(f"tensor_agent.considered.{tensor_agent.name}")
        if self.policy is not None:
            try:
                bridge = record_tensor_context(ctx, self.name, actor_id, legal)
                out = self.policy.act_unit(ctx, actor_id, legal)
                metadata = {"unit_name": uname, "bridge": bridge, "tensor_tasks": tensor_tasks[:3]}
                metadata.update(unit_route_context(ctx, actor_id, legal, unit_name=uname))
                metadata.update(tensor_agent.metadata())
                decision = coerce_decision(
                    out,
                    legal,
                    DecisionSource.TENSOR_POLICY,
                    default_score=0.7,
                    reason=f"{tensor_agent.name} policy {uname}",
                    metadata=metadata,
                )
                if decision.action_name is not None:
                    return repair_engineer_task_alignment(
                        ctx,
                        actor_id,
                        decision,
                        legal,
                        tensor_tasks,
                        tensor_agent.name,
                    )
                ctx.blackboard.bump("fallback.invalid_tensor")
                ctx.blackboard.log_event(
                    f"engineer policy invalid action: {out!r}"
                )
            except Exception as exc:
                ctx.blackboard.bump("fallback.invalid_tensor")
                ctx.blackboard.log_event(f"engineer policy failed: {exc!r}")
        if not action_source_allowed(ctx, DecisionSource.HEURISTIC):
            return ActionDecision(
                None,
                0.0,
                DecisionSource.HEURISTIC,
                reason="heuristic engineer proposal disabled by source governance",
                metadata={"unit_name": uname, **tensor_agent.metadata()},
            )

        def find(kw):
            for a in legal:
                if kw in _norm(a):
                    return a
            return None

        task_action = task_driven_engineer_action(legal, tensor_tasks)
        if task_action is not None:
            action_name, task = task_action
            return ActionDecision(
                action_name,
                0.62,
                DecisionSource.HEURISTIC,
                reason=f"engineer task_board={task.get('tensor_agent')}",
                metadata={
                    "unit_name": uname,
                    "task_objective": task.get("objective"),
                    "task_categories": task.get("expected_action_categories", []),
                    **tensor_agent.metadata(),
                },
            )

        if "settlers" in uname:
            return ActionDecision(
                find("build city") or find("goto") or find("move") or legal[0],
                0.7,
                DecisionSource.HEURISTIC,
                reason=f"settler heuristic {uname}",
                metadata={"unit_name": uname, **tensor_agent.metadata()},
            )
        if "workers" in uname or "engineers" in uname:
            for kw in ("build road", "irrigation", "mine", "transform", "goto", "move"):
                hit = find(kw)
                if hit:
                    return ActionDecision(
                        hit,
                        0.5,
                        DecisionSource.HEURISTIC,
                        reason=f"worker heuristic={kw}",
                        metadata={"unit_name": uname, **tensor_agent.metadata()},
                    )
        if "explorer" in uname or "scout" in uname:
            return ActionDecision(
                find("auto explore") or find("explore") or find("goto") or find("move") or legal[0],
                0.4,
                DecisionSource.HEURISTIC,
                reason=f"explorer heuristic {uname}",
                metadata={"unit_name": uname, **tensor_agent.metadata()},
            )
        return ActionDecision(
            legal[0],
            0.3,
            DecisionSource.HEURISTIC,
            reason=f"engineer fallback {uname}",
            metadata={"unit_name": uname, **tensor_agent.metadata()},
        )


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")
