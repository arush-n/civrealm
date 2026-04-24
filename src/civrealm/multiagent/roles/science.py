"""Science advisor: tech selection. Follows strategist tech_focus."""
from typing import List

from civrealm.multiagent.arbiter import Proposal
from civrealm.multiagent.roles.base_role import BaseRole, RoleContext


class ScienceRole(BaseRole):
    name = "science"
    base_priority = 0.8
    handles_ctrl_types = ["tech"]

    def __init__(self, llm_client=None):
        self.llm = llm_client

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("tech", {})
        proposals: List[Proposal] = []
        focus = [f.lower() for f in ctx.blackboard.goals.tech_focus]
        for actor_id, actions in avail.items():
            if ("tech", actor_id) in ctx.already_planned_actors:
                continue
            legal = [a for a, ok in actions.items() if ok]
            if not legal:
                continue
            pick = None
            low = {a.lower(): a for a in legal}
            for want in focus:
                for k, orig in low.items():
                    if want.lower() in k:
                        pick = orig
                        break
                if pick:
                    break
            if pick is None:
                pick = legal[0]
            proposals.append(Proposal(
                role_name=self.name,
                ctrl_type="tech",
                actor_id=actor_id,
                action_name=pick,
                score=0.5,
                reason=f"tech follows strategist focus={focus[:2]}",
            ))
        return proposals
