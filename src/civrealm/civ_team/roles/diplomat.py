"""Diplomat: dipl/player ctrl_types via Ollama or heuristic."""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.roles.base import BaseRole, RoleContext, legal_actions_for


class DiplomatRole(BaseRole):
    name = "diplomat"
    base_priority = 1.1
    handles_ctrl_types = ["dipl", "player"]

    def __init__(self, llm=None):
        self.llm = llm

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = ctx.info.get("available_actions", {}) or {}
        proposals: List[Proposal] = []
        for ctrl_type in self.handles_ctrl_types:
            for actor_id, actions in (avail.get(ctrl_type, {}) or {}).items():
                if (ctrl_type, actor_id) in ctx.already_planned_actors:
                    continue
                legal = legal_actions_for(ctx, ctrl_type, actor_id, actions)
                if not legal:
                    continue
                pick = self._choose(ctx, ctrl_type, actor_id, legal)
                if pick is None:
                    continue
                proposals.append(Proposal(
                    role_name=self.name,
                    ctrl_type=ctrl_type,
                    actor_id=actor_id,
                    action_name=pick,
                    score=0.6,
                    reason=f"diplomat {ctrl_type}:{actor_id}",
                ))
        return proposals

    def _choose(self, ctx, ctrl_type, actor_id, legal):
        if self.llm is not None:
            try:
                pick = self.llm.choose_dipl(ctx, ctrl_type, actor_id, legal)
                if pick in legal:
                    return pick
            except Exception as exc:
                ctx.blackboard.log_event(f"diplomat LLM failed: {exc!r}")
        prefer = ["peace", "accept", "ceasefire", "cease fire", "trade", "meet",
                  "propose", "cancel", "withdraw", "declare_war"]
        for key in prefer:
            for a in legal:
                if key in _norm(a):
                    return a
        return legal[0]


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")
