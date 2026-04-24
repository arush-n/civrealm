"""Economy: government form / tax. Matches strategist tech weight."""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.roles.base import BaseRole, RoleContext, legal_actions_for


class EconomyRole(BaseRole):
    name = "economy"
    base_priority = 0.7
    handles_ctrl_types = ["gov"]

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("gov", {})
        proposals: List[Proposal] = []
        prefer_tech = ctx.blackboard.goals.tech_weight >= 0.3
        candidates = (["republic", "democracy"] if prefer_tech
                      else ["monarchy", "despotism"])
        for actor_id, actions in avail.items():
            if ("gov", actor_id) in ctx.already_planned_actors:
                continue
            legal = legal_actions_for(ctx, "gov", actor_id, actions)
            if not legal:
                continue
            pick = None
            for want in candidates:
                for a in legal:
                    if want in _norm(a):
                        pick = a
                        break
                if pick:
                    break
            pick = pick or legal[0]
            proposals.append(Proposal(
                role_name=self.name,
                ctrl_type="gov",
                actor_id=actor_id,
                action_name=pick,
                score=0.4,
                reason="gov matches tech weight",
            ))
        return proposals


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")
