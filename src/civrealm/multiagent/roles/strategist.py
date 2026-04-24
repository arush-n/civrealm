"""Strategist: long-horizon planner. LLM backend if available, else heuristic."""
from typing import Any, Dict, List, Optional

from civrealm.multiagent.arbiter import Proposal
from civrealm.multiagent.blackboard import GoalVector, TeamBlackboard
from civrealm.multiagent.roles.base_role import BaseRole, RoleContext


class StrategistRole(BaseRole):
    """Emits a GoalVector every `replan_every` turns. Does NOT emit env actions."""

    name = "strategist"
    base_priority = 0.0

    def __init__(self, llm_client=None, replan_every: int = 5):
        self.llm = llm_client
        self.replan_every = replan_every

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        turn = ctx.info.get("turn", 0)
        bb = ctx.blackboard
        if turn - bb.last_strategist_turn >= self.replan_every:
            bb.goals = self._plan(ctx)
            bb.last_strategist_turn = turn
            bb.log_event(f"T{turn} strategist replan: {bb.goals.notes[:80]}")
        return []  # strategist never drives the env directly

    def _plan(self, ctx: RoleContext) -> GoalVector:
        if self.llm is not None:
            try:
                return self._plan_llm(ctx)
            except Exception as exc:
                ctx.blackboard.log_event(f"LLM strategist failed: {exc!r}")
        return self._plan_heuristic(ctx)

    # --- heuristic ---------------------------------------------------------
    def _plan_heuristic(self, ctx: RoleContext) -> GoalVector:
        info = ctx.info
        llm_info = info.get("llm_info", {}) or {}
        my_cities = _count(llm_info.get("city", {}).get("city_dict", {}))
        my_units = _count(llm_info.get("unit", {}).get("unit_dict", {}))
        enemies_near = _count(llm_info.get("others_unit", {}) or {})

        g = GoalVector()
        if my_cities < 3:
            g.expansion_weight = 0.55
            g.military_weight = 0.15
            g.tech_weight = 0.20
            g.diplomacy_weight = 0.10
            g.notes = "early-game: prioritize settling new cities"
        elif enemies_near > my_units:
            g.expansion_weight = 0.10
            g.military_weight = 0.55
            g.tech_weight = 0.20
            g.diplomacy_weight = 0.15
            g.notes = "threat detected: raise military, open dipl channel"
        else:
            g.expansion_weight = 0.25
            g.military_weight = 0.25
            g.tech_weight = 0.35
            g.diplomacy_weight = 0.15
            g.notes = "stable: emphasize tech and balanced growth"
        g.tech_focus = ["Pottery", "Bronze Working", "Currency", "The Wheel"]
        g.build_focus = ["Granary", "Barracks", "Marketplace", "Library"]
        return g.normalized()

    # --- LLM ---------------------------------------------------------------
    def _plan_llm(self, ctx: RoleContext) -> GoalVector:
        """Override or replace self.llm to integrate a real LLM strategist.

        Your llm_client must expose `.plan(prompt: str) -> GoalVector`.
        """
        prompt = _format_strategy_prompt(ctx)
        return self.llm.plan(prompt)


def _count(d: Optional[Dict[str, Any]]) -> int:
    if not isinstance(d, dict):
        return 0
    return len(d)


def _format_strategy_prompt(ctx: RoleContext) -> str:
    info = ctx.info
    turn = info.get("turn", "?")
    llm_info = info.get("llm_info", {}) or {}
    recent = "\n".join(f"- {e}" for e in ctx.blackboard.recent_events[-8:])
    return (
        f"You are the Strategist for a civilization in Freeciv. Turn {turn}.\n"
        f"Recent events:\n{recent or '(none)'}\n"
        f"Cities: {_count(llm_info.get('city', {}).get('city_dict', {}))}  "
        f"Units: {_count(llm_info.get('unit', {}).get('unit_dict', {}))}  "
        f"Enemy units visible: {_count(llm_info.get('others_unit', {}))}\n"
        "Return a GoalVector balancing expansion, military, tech, diplomacy in [0,1] "
        "(sum=1), plus a primary_rival player id if any, tech_focus list, "
        "build_focus list, and per-player stances."
    )
