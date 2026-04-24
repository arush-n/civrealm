"""City Governor: production, buildings, worker allocation."""
from typing import List

from civrealm.multiagent.arbiter import Proposal
from civrealm.multiagent.roles.base_role import BaseRole, RoleContext


class GovernorRole(BaseRole):
    name = "governor"
    base_priority = 1.0
    handles_ctrl_types = ["city"]

    def __init__(self, tensor_policy=None):
        self.policy = tensor_policy

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("city", {})
        proposals: List[Proposal] = []
        focus = [f.lower() for f in ctx.blackboard.goals.build_focus]
        for actor_id, actions in avail.items():
            if ("city", actor_id) in ctx.already_planned_actors:
                continue
            legal = [a for a, ok in actions.items() if ok]
            if not legal:
                continue
            action = self._choose(ctx, actor_id, legal, focus)
            if action is None:
                continue
            proposals.append(Proposal(
                role_name=self.name,
                ctrl_type="city",
                actor_id=actor_id,
                action_name=action,
                score=0.55,
                urgency=0.1,
                reason="city production",
            ))
        return proposals

    def _choose(self, ctx, city_id, legal, focus):
        if self.policy is not None:
            try:
                return self.policy.act_city(ctx, city_id, legal)
            except Exception as exc:
                ctx.blackboard.log_event(f"governor policy failed: {exc!r}")
        # Prefer building items from strategist's build_focus list.
        low = {a.lower(): a for a in legal}
        for want in focus:
            for k, orig in low.items():
                if want in k and "produce" in k:
                    return orig
        for keyword in ("produce_granary", "produce_barracks", "produce_library",
                        "produce_marketplace", "produce_settlers", "produce_workers",
                        "produce_warriors", "buy_production"):
            for k, orig in low.items():
                if keyword in k:
                    return orig
        return legal[0]
