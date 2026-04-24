"""Strategist: every N turns, produces a GoalVector. LLM via Ollama or heuristic."""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.roles.base import BaseRole, RoleContext
from civrealm.civ_team.state_summary import count_entities


class StrategistRole(BaseRole):
    name = "strategist"
    base_priority = 0.0

    def __init__(self, llm=None, replan_every: int = 5):
        self.llm = llm
        self.replan_every = replan_every

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        turn = ctx.info.get("turn", 0)
        bb = ctx.blackboard
        if turn - bb.last_strategist_turn >= self.replan_every:
            bb.goals = self._plan(ctx)
            bb.last_strategist_turn = turn
            bb.log_event(f"T{turn} strategist: {bb.goals.notes[:100]}")
        return []

    def _plan(self, ctx: RoleContext) -> GoalVector:
        if self.llm is not None:
            try:
                plan = self.llm.plan(ctx)
                if plan is not None:
                    return plan.normalized()
            except Exception as exc:
                ctx.blackboard.log_event(f"strategist LLM failed: {exc!r}")
        return self._heuristic_plan(ctx)

    def _heuristic_plan(self, ctx: RoleContext) -> GoalVector:
        info = ctx.info
        n_cities = count_entities(info, ctx.observation, "city")
        n_units = count_entities(info, ctx.observation, "unit")
        n_enemies = count_entities(info, ctx.observation, "others_unit")
        g = GoalVector()
        if n_cities < 3:
            g.expansion_weight, g.military_weight = 0.55, 0.15
            g.tech_weight, g.diplomacy_weight = 0.20, 0.10
            g.notes = "early game: settle"
        elif n_enemies > n_units:
            g.expansion_weight, g.military_weight = 0.10, 0.55
            g.tech_weight, g.diplomacy_weight = 0.20, 0.15
            g.notes = "threat: militarize"
        else:
            g.expansion_weight, g.military_weight = 0.25, 0.25
            g.tech_weight, g.diplomacy_weight = 0.35, 0.15
            g.notes = "stable: tech + balanced"
        g.tech_focus = ["Pottery", "Bronze Working", "Currency", "The Wheel"]
        g.build_focus = ["Granary", "Barracks", "Marketplace", "Library"]
        return g.normalized()
