"""Diplomat: handles dipl ctrl_type actions. LLM backend if available."""
from typing import List

from civrealm.multiagent.arbiter import Proposal
from civrealm.multiagent.roles.base_role import BaseRole, RoleContext


class DiplomatRole(BaseRole):
    name = "diplomat"
    base_priority = 1.1
    handles_ctrl_types = ["dipl", "player"]

    def __init__(self, llm_client=None):
        self.llm = llm_client

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = ctx.info.get("available_actions", {}) or {}
        proposals: List[Proposal] = []

        for ctrl_type in ("dipl", "player"):
            if ctrl_type not in avail:
                continue
            for actor_id, actions in avail[ctrl_type].items():
                if (ctrl_type, actor_id) in ctx.already_planned_actors:
                    continue
                legal = [a for a, ok in actions.items() if ok]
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
                    urgency=0.0,
                    reason=f"diplomat handling {ctrl_type}:{actor_id}",
                ))
        return proposals

    def _choose(self, ctx: RoleContext, ctrl_type, actor_id, legal):
        if self.llm is not None:
            try:
                return self.llm.choose_dipl(ctx, ctrl_type, actor_id, legal)
            except Exception as exc:
                ctx.blackboard.log_event(f"LLM diplomat failed: {exc!r}")
        # Heuristic: honor current stance. Prefer peaceful / trade actions.
        preferred_order = ["peace", "accept", "ceasefire", "trade", "meet",
                           "propose", "cancel", "withdraw", "declare_war"]
        lowered = {a.lower(): a for a in legal}
        for key in preferred_order:
            for k, orig in lowered.items():
                if key in k:
                    return orig
        return legal[0]
