"""Military: combat units. Tensor RL hook when a trained policy is available."""
from typing import List

from civrealm.multiagent.arbiter import Proposal
from civrealm.multiagent.roles.base_role import BaseRole, RoleContext


MILITARY_UNIT_KEYWORDS = (
    "warrior", "phalanx", "legion", "horsemen", "chariot", "archers",
    "catapult", "knights", "pikemen", "musketeers", "riflemen",
    "cannon", "cavalry", "dragoons", "artillery", "tank", "mech", "marines",
)

ATTACK_KEYWORDS = ("attack", "bombard", "pillage", "fortify", "sentry", "goto")


class MilitaryRole(BaseRole):
    name = "military"
    base_priority = 1.2
    handles_ctrl_types = ["unit"]

    def __init__(self, tensor_policy=None):
        self.policy = tensor_policy  # optional: RL policy head restricted to military

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("unit", {})
        llm_info = (ctx.info.get("llm_info") or {}).get("unit", {})
        proposals: List[Proposal] = []

        for actor_id, actions in avail.items():
            if ("unit", actor_id) in ctx.already_planned_actors:
                continue
            unit_name = _unit_name(llm_info, actor_id)
            if not _is_military(unit_name):
                continue
            legal = [a for a, ok in actions.items() if ok]
            if not legal:
                continue

            action = self._choose(ctx, actor_id, unit_name, legal)
            if action is None:
                continue
            urgency = 0.6 if _enemy_adjacent(ctx, actor_id) else 0.1
            proposals.append(Proposal(
                role_name=self.name,
                ctrl_type="unit",
                actor_id=actor_id,
                action_name=action,
                score=0.7,
                urgency=urgency,
                reason=f"military unit {unit_name}",
            ))
        return proposals

    def _choose(self, ctx, actor_id, unit_name, legal):
        if self.policy is not None:
            try:
                return self.policy.act_unit(ctx, actor_id, legal)
            except Exception as exc:
                ctx.blackboard.log_event(f"military policy failed: {exc!r}")
        # Heuristic: attack > fortify > goto (toward rival) > first legal.
        for key in ("attack", "bombard"):
            for a in legal:
                if key in a.lower():
                    return a
        for key in ("fortify", "sentry"):
            for a in legal:
                if key in a.lower():
                    return a
        for a in legal:
            if a.lower().startswith("goto"):
                return a
        return legal[0]


def _unit_name(llm_info, actor_id) -> str:
    unit_dict = llm_info.get("unit_dict", {}) or {}
    for k in unit_dict:
        # keys look like "Warriors 101"
        parts = k.split(" ")
        if parts and parts[-1].isdigit() and int(parts[-1]) == actor_id:
            return " ".join(parts[:-1]).lower()
    return ""


def _is_military(unit_name: str) -> bool:
    return any(kw in unit_name for kw in MILITARY_UNIT_KEYWORDS)


def _enemy_adjacent(ctx: RoleContext, actor_id: int) -> bool:
    # Lightweight heuristic: if any other-civ unit is visible, flag urgency.
    others = (ctx.info.get("llm_info") or {}).get("others_unit") or {}
    return bool(others)
