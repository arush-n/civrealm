"""Economy advisor: government / tax-rate decisions."""
from typing import List

from civrealm.multiagent.arbiter import Proposal
from civrealm.multiagent.roles.base_role import BaseRole, RoleContext


class EconomyRole(BaseRole):
    name = "economy"
    base_priority = 0.7
    handles_ctrl_types = ["gov", "player"]

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("gov", {})
        proposals: List[Proposal] = []
        for actor_id, actions in avail.items():
            if ("gov", actor_id) in ctx.already_planned_actors:
                continue
            legal = [a for a, ok in actions.items() if ok]
            if not legal:
                continue
            # Prefer tech-friendly gov when tech weight is high.
            prefer_tech = ctx.blackboard.goals.tech_weight >= 0.3
            candidates = ["republic", "democracy"] if prefer_tech else ["monarchy", "despotism"]
            pick = None
            for want in candidates:
                for a in legal:
                    if want in a.lower():
                        pick = a
                        break
                if pick:
                    break
            if pick is None:
                pick = legal[0]
            proposals.append(Proposal(
                role_name=self.name,
                ctrl_type="gov",
                actor_id=actor_id,
                action_name=pick,
                score=0.4,
                reason="gov choice matches strategist tech weight",
            ))
        return proposals
