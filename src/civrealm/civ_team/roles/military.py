"""Military: combat units. Pluggable NN policy via `policy.act_unit(ctx, actor_id, legal)`."""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.roles.base import (
    BaseRole, RoleContext, legal_actions_for, unit_name_from_ctx,
)


MILITARY_KEYWORDS = (
    "warrior", "phalanx", "legion", "horsemen", "chariot", "archers",
    "catapult", "knights", "pikemen", "musketeers", "riflemen",
    "cannon", "cavalry", "dragoons", "artillery", "tank", "mech", "marines",
)


class MilitaryRole(BaseRole):
    name = "military"
    base_priority = 1.2
    handles_ctrl_types = ["unit"]

    def __init__(self, policy=None):
        self.policy = policy

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("unit", {})
        enemies = (ctx.info.get("llm_info") or {}).get("others_unit") or {}
        proposals: List[Proposal] = []
        for actor_id, actions in avail.items():
            if ("unit", actor_id) in ctx.already_planned_actors:
                continue
            uname = unit_name_from_ctx(ctx, actor_id) or ""
            if not any(kw in uname for kw in MILITARY_KEYWORDS):
                continue
            legal = legal_actions_for(ctx, "unit", actor_id, actions)
            if not legal:
                continue
            action, score = self._choose(ctx, actor_id, uname, legal)
            if action is None:
                continue
            urgency = 0.6 if enemies else 0.1
            proposals.append(Proposal(
                role_name=self.name,
                ctrl_type="unit",
                actor_id=actor_id,
                action_name=action,
                score=score,
                urgency=urgency,
                reason=f"military {uname}",
            ))
        return proposals

    def _choose(self, ctx, actor_id, uname, legal):
        if self.policy is not None:
            try:
                out = self.policy.act_unit(ctx, actor_id, legal)
                if isinstance(out, tuple):
                    return out
                if out in legal:
                    return out, 0.8
            except Exception as exc:
                ctx.blackboard.log_event(f"military policy failed: {exc!r}")
        for key in ("attack", "bombard"):
            for a in legal:
                if key in _norm(a):
                    return a, 0.7
        for key in ("fortify", "sentry"):
            for a in legal:
                if key in _norm(a):
                    return a, 0.4
        for a in legal:
            if _norm(a).startswith(("goto", "move")):
                return a, 0.3
        return legal[0], 0.2


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")
