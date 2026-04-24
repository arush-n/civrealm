"""Science: follows strategist tech_focus."""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.roles.base import BaseRole, RoleContext, legal_actions_for


class ScienceRole(BaseRole):
    name = "science"
    base_priority = 0.8
    handles_ctrl_types = ["tech"]

    def __init__(self, llm=None):
        self.llm = llm

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("tech", {})
        focus = [f.lower() for f in ctx.blackboard.goals.tech_focus]
        proposals: List[Proposal] = []
        for actor_id, actions in avail.items():
            if ("tech", actor_id) in ctx.already_planned_actors:
                continue
            legal = legal_actions_for(ctx, "tech", actor_id, actions)
            if not legal:
                continue
            pick = self._choose(ctx, legal, focus)
            proposals.append(Proposal(
                role_name=self.name,
                ctrl_type="tech",
                actor_id=actor_id,
                action_name=pick,
                score=0.5,
                reason=f"tech focus={focus[:2]}",
            ))
        return proposals

    def _choose(self, ctx: RoleContext, legal: List[str], focus: List[str]) -> str:
        if self.llm is not None:
            try:
                pick = self.llm.choose_tech(ctx, legal)
                if pick in legal:
                    return pick
            except Exception as exc:
                ctx.blackboard.log_event(f"science LLM failed: {exc!r}")
        low = {_norm(a): a for a in legal}
        for want in focus:
            for k, orig in low.items():
                if want in k:
                    return orig
        return legal[0]


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")
