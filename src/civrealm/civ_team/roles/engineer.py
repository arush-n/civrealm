"""Engineer/Explorer: settlers, workers, scouts, caravans."""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.roles.base import (
    BaseRole, RoleContext, legal_actions_for, unit_name_from_ctx,
)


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
            if not legal:
                continue
            action, score = self._choose(ctx, uname, legal)
            if action is None:
                continue
            proposals.append(Proposal(
                role_name=self.name,
                ctrl_type="unit",
                actor_id=actor_id,
                action_name=action,
                score=score,
                urgency=0.2 if "settlers" in uname else 0.05,
                reason=f"engineer {uname}",
            ))
        return proposals

    def _choose(self, ctx, uname, legal):
        if self.policy is not None:
            try:
                out = self.policy.act_unit(ctx, uname, legal)
                if isinstance(out, tuple):
                    return out
                if out in legal:
                    return out, 0.7
            except Exception as exc:
                ctx.blackboard.log_event(f"engineer policy failed: {exc!r}")

        def find(kw):
            for a in legal:
                if kw in _norm(a):
                    return a
            return None

        if "settlers" in uname:
            return (find("build city") or find("goto") or find("move") or legal[0]), 0.7
        if "workers" in uname or "engineers" in uname:
            for kw in ("build road", "irrigation", "mine", "transform", "goto", "move"):
                hit = find(kw)
                if hit:
                    return hit, 0.5
        if "explorer" in uname or "scout" in uname:
            return (find("auto explore") or find("explore") or find("goto") or find("move") or legal[0]), 0.4
        return legal[0], 0.3


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")
