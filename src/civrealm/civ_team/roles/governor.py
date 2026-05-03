"""City Governor: production, buildings. Uses strategist build_focus."""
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
)
from civrealm.civ_team.roles.executors.city_safety import (
    city_action_safety_report,
    city_safety_digest,
    should_abstain_city_surface,
)
from civrealm.civ_team.roles.executors.city_selection import (
    repair_governor_task_alignment,
    task_driven_governor_action,
)
from civrealm.civ_team.roles.executors.focused import classify_governor_tensor_agent
from civrealm.civ_team.roles.executors.city_tracing import (
    city_metadata,
    record_queue_preservation,
)
from civrealm.civ_team.strategy.task_board import tasks_for_tensor_agent
from civrealm.civ_team.strategy.task_board import tasks_for_role


class GovernorRole(BaseRole):
    name = "governor"
    base_priority = 1.0
    handles_ctrl_types = ["city"]

    def __init__(self, policy=None):
        self.policy = policy

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("city", {})
        focus = [f.lower() for f in ctx.blackboard.goals.build_focus]
        proposals: List[Proposal] = []
        for actor_id, actions in avail.items():
            if ("city", actor_id) in ctx.already_planned_actors:
                continue
            raw_legal = legal_actions_for(ctx, "city", actor_id, actions)
            allow_tile_micro = (
                True
                if getattr(self.policy, "allow_city_tile_micro", False)
                else None
            )
            safety = city_action_safety_report(
                ctx,
                actor_id,
                raw_legal,
                allow_tile_micro=allow_tile_micro,
            )
            legal = list(safety["candidate_legal_actions"])
            if not legal:
                continue
            if should_abstain_city_surface(safety):
                record_queue_preservation(ctx, actor_id, safety)
                continue
            decision = self._choose(ctx, actor_id, legal, focus, safety)
            proposal = proposal_from_decision(
                role_name=self.name,
                ctrl_type="city",
                actor_id=actor_id,
                decision=decision,
                urgency=0.1,
                reason="city production",
            )
            if proposal is not None:
                proposals.append(proposal)
        return proposals

    def _choose(self, ctx, city_id, legal, focus, safety) -> ActionDecision:
        goal = ctx.blackboard.goals.as_dict()
        tensor_agent = classify_governor_tensor_agent(
            [],
            focus,
            goal,
        )
        tensor_tasks = tasks_for_tensor_agent(ctx.blackboard, tensor_agent.name)
        ctx.blackboard.bump(f"tensor_agent.considered.{tensor_agent.name}")
        base_metadata = city_metadata(
            ctx, city_id, legal, safety, tensor_agent,
        )
        model_repair = False
        model_repair_reason = ""
        if self.policy is not None:
            try:
                bridge = record_tensor_context(
                    ctx,
                    self.name,
                    city_id,
                    legal,
                    extra={"city_action_safety": city_safety_digest(safety)},
                )
                out = self.policy.act_city(ctx, city_id, legal)
                metadata = {**base_metadata, "bridge": bridge, "tensor_tasks": tensor_tasks[:3]}
                decision = coerce_decision(
                    out,
                    legal,
                    DecisionSource.TENSOR_POLICY,
                    default_score=0.8,
                    reason=f"{tensor_agent.name} policy",
                    metadata=metadata,
                )
                if decision.action_name is not None:
                    chosen_agent = classify_governor_tensor_agent(
                        [decision.action_name],
                        focus,
                        goal,
                    )
                    chosen_tasks = tasks_for_tensor_agent(ctx.blackboard, chosen_agent.name)
                    role_tasks = tasks_for_role(ctx.blackboard, self.name)
                    repair_tasks = _dedupe_tasks([*chosen_tasks, *role_tasks])
                    decision.metadata.update(chosen_agent.metadata())
                    decision.metadata["tensor_tasks"] = repair_tasks[:3]
                    return repair_governor_task_alignment(
                        ctx,
                        decision,
                        legal,
                        repair_tasks,
                        chosen_agent.name,
                    )
                ctx.blackboard.bump("fallback.invalid_tensor")
                ctx.blackboard.log_event(
                    f"governor policy invalid action: {out!r}"
                )
                model_repair = True
                model_repair_reason = "invalid_tensor_action"
            except Exception as exc:
                ctx.blackboard.bump("fallback.invalid_tensor")
                ctx.blackboard.log_event(f"governor policy failed: {exc!r}")
                model_repair = True
                model_repair_reason = f"tensor_exception:{type(exc).__name__}"
        if not action_source_allowed(ctx, DecisionSource.HEURISTIC):
            return ActionDecision(
                None,
                0.0,
                DecisionSource.HEURISTIC,
                reason="heuristic city proposal disabled by source governance",
                metadata=base_metadata,
            )
        low = {_norm(a): a for a in legal}
        plan = (ctx.blackboard.city_plans or {}).get(city_id) or {}
        planned_focus = [
            str(x).lower() for x in plan.get("keywords", [])
        ]
        task_action = task_driven_governor_action(legal, tensor_tasks)
        if task_action is not None:
            action_name, task = task_action
            return ActionDecision(
                action_name,
                0.68,
                DecisionSource.HEURISTIC,
                reason=f"city task_board={task.get('tensor_agent')}",
                metadata={
                    "task_objective": task.get("objective"),
                    "task_categories": task.get("expected_action_categories", []),
                    **_repair_metadata(base_metadata, model_repair, model_repair_reason),
                },
            )
        for want in planned_focus + focus:
            for k, orig in low.items():
                if want in k and "produce" in k:
                    return ActionDecision(
                        orig,
                        0.7,
                        DecisionSource.HEURISTIC,
                        reason=f"city focus={want}",
                        metadata={
                            "city_plan": plan.get("focus"),
                            **_repair_metadata(base_metadata, model_repair, model_repair_reason),
                        },
                    )
        for kw in ("produce granary", "produce barracks", "produce library",
                  "produce marketplace", "produce settlers", "produce workers",
                  "produce warriors", "buy production"):
            for k, orig in low.items():
                if kw in k:
                    return ActionDecision(
                        orig,
                        0.5,
                        DecisionSource.HEURISTIC,
                        reason=f"city heuristic={kw}",
                        metadata=_repair_metadata(base_metadata, model_repair, model_repair_reason),
                    )
        return ActionDecision(
            legal[0],
            0.3,
            DecisionSource.HEURISTIC,
            reason="city fallback",
            metadata=_repair_metadata(base_metadata, model_repair, model_repair_reason),
        )


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")


def _repair_metadata(metadata: dict, model_repair: bool, reason: str) -> dict:
    out = dict(metadata)
    if model_repair:
        out["model_repair"] = True
        out["repair_from_model_failure"] = True
        out["model_repair_reason"] = reason or "invalid_tensor_action"
    return out


def _dedupe_tasks(tasks: List[dict]) -> List[dict]:
    seen = set()
    out: List[dict] = []
    for task in tasks:
        key = str(task.get("task_id") or (task.get("tensor_agent"), task.get("objective")))
        if key in seen:
            continue
        seen.add(key)
        out.append(task)
    return out
