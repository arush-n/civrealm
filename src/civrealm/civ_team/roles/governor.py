"""City Governor: production, buildings. Uses strategist build_focus."""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.roles.base import BaseRole, RoleContext, legal_actions_for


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
            legal = legal_actions_for(ctx, "city", actor_id, actions)
            if not legal:
                continue
            action, score = self._choose(ctx, actor_id, legal, focus)
            if action is None:
                continue
            proposals.append(Proposal(
                role_name=self.name,
                ctrl_type="city",
                actor_id=actor_id,
                action_name=action,
                score=score,
                urgency=0.1,
                reason="city production",
            ))
        return proposals

    def _choose(self, ctx, city_id, legal, focus):
        if self.policy is not None:
            try:
                out = self.policy.act_city(ctx, city_id, legal)
                if isinstance(out, tuple):
                    return out
                if out in legal:
                    return out, 0.8
            except Exception as exc:
                ctx.blackboard.log_event(f"governor policy failed: {exc!r}")
        low = {_norm(a): a for a in legal}
        for want in focus:
            for k, orig in low.items():
                if want in k and "produce" in k:
                    return orig, 0.7
        for kw in ("produce granary", "produce barracks", "produce library",
                  "produce marketplace", "produce settlers", "produce workers",
                  "produce warriors", "buy production"):
            for k, orig in low.items():
                if kw in k:
                    return orig, 0.5
        return legal[0], 0.3


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")
