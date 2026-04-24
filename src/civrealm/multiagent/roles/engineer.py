"""Engineer/Explorer: settlers, workers, scouts."""
from typing import List

from civrealm.multiagent.arbiter import Proposal
from civrealm.multiagent.roles.base_role import BaseRole, RoleContext


ENGINEER_UNIT_KEYWORDS = ("settlers", "workers", "engineers", "explorer", "diplomat", "caravan")


class EngineerRole(BaseRole):
    name = "engineer"
    base_priority = 0.9
    handles_ctrl_types = ["unit"]

    def __init__(self, tensor_policy=None):
        self.policy = tensor_policy

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("unit", {})
        llm_info = (ctx.info.get("llm_info") or {}).get("unit", {})
        proposals: List[Proposal] = []

        for actor_id, actions in avail.items():
            if ("unit", actor_id) in ctx.already_planned_actors:
                continue
            name = _unit_name(llm_info, actor_id)
            if not any(kw in name for kw in ENGINEER_UNIT_KEYWORDS):
                continue
            legal = [a for a, ok in actions.items() if ok]
            if not legal:
                continue
            action = self._choose(ctx, name, legal)
            if action is None:
                continue
            proposals.append(Proposal(
                role_name=self.name,
                ctrl_type="unit",
                actor_id=actor_id,
                action_name=action,
                score=0.5,
                urgency=0.2 if "settlers" in name else 0.05,
                reason=f"engineer unit {name}",
            ))
        return proposals

    def _choose(self, ctx, unit_name, legal):
        if self.policy is not None:
            try:
                return self.policy.act_unit(ctx, unit_name, legal)
            except Exception as exc:
                ctx.blackboard.log_event(f"engineer policy failed: {exc!r}")
        # Heuristic by unit kind.
        def find(kw):
            for a in legal:
                if kw in a.lower():
                    return a
            return None

        if "settlers" in unit_name:
            return find("build_city") or find("goto") or legal[0]
        if "workers" in unit_name or "engineers" in unit_name:
            for kw in ("build_road", "build_irrigation", "build_mine", "transform", "goto"):
                hit = find(kw)
                if hit:
                    return hit
        if "explorer" in unit_name or "scout" in unit_name:
            return find("goto") or find("auto_explore") or legal[0]
        return legal[0]


def _unit_name(llm_info, actor_id) -> str:
    unit_dict = llm_info.get("unit_dict", {}) or {}
    for k in unit_dict:
        parts = k.split(" ")
        if parts and parts[-1].isdigit() and int(parts[-1]) == actor_id:
            return " ".join(parts[:-1]).lower()
    return ""
