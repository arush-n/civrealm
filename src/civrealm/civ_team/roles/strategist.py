"""Strategist: every N turns, produces a GoalVector. LLM via Ollama or heuristic."""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.architecture.council_router import (
    live_role_handoffs,
    route_goal_through_council,
)
from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.foreign_relations import relation_summary
from civrealm.civ_team.llm.strategist_turn_cache import StrategistTurnCache
from civrealm.civ_team.roles.base import BaseRole, RoleContext
from civrealm.civ_team.roles.strategist_recovery import (
    goal_output_text,
    reuse_last_llm_goal,
)
from civrealm.civ_team.runtime.domain_model.state_summary import count_entities
from civrealm.civ_team.strategy.early_game import (
    EARLY_GAME_MAX_TURN,
    apply_opening_to_goal,
    early_game_context,
    extract_early_game_state,
    opening_blend_for_goal,
    opening_by_name,
)
from civrealm.civ_team.strategy.emergent import (
    apply_directive_to_goal,
    directive_by_name,
    emergent_strategy_context,
)
from civrealm.civ_team.strategy.goal_grounding import ground_goal_for_gameplay
from civrealm.civ_team.strategy.planning_memory import refresh_long_horizon_state

class StrategistRole(BaseRole):
    name = "strategist"
    base_priority = 0.0

    def __init__(self, llm=None, replan_every: int = 5):
        self.llm = llm
        self.replan_every = replan_every
        self.turn_cache = StrategistTurnCache.from_env()

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        turn = ctx.info.get("turn", 0)
        bb = ctx.blackboard
        if turn - bb.last_strategist_turn >= self.replan_every:
            llm_goals_before = float(bb.metrics.get("goal_source.llm", 0.0))
            goals = self._with_relation_stances(self._plan(ctx), ctx)
            goals, council_decision = route_goal_through_council(
                goals,
                bb,
                source=self.name,
            )
            goals = ground_goal_for_gameplay(goals, ctx)
            if not bb.set_shared_state("goals", goals, self.name):
                return []
            if float(bb.metrics.get("goal_source.llm", 0.0)) > llm_goals_before:
                bb.record_llm_output(
                    "strategist",
                    goal_output_text(goals),
                    payload={
                        "effective_goal": goals.as_dict(),
                        "post_grounding": True,
                        "post_council": True,
                    },
                )
            directive = dict(bb.strategy_directive or {})
            directive["council_decision"] = {
                "source": "council",
                "agenda_domain": council_decision.agenda_domain,
                "proposal_id": council_decision.winner.proposal_id,
                "doctrine": council_decision.winner.doctrine,
                "summary": council_decision.winner.summary,
                "executor_handoffs": [
                    dict(row) for row in live_role_handoffs(council_decision)
                ],
            }
            bb.set_shared_state("strategy_directive", directive, self.name)
            refresh_long_horizon_state(ctx, goals, council_decision)
            bb.last_strategist_turn = turn
            bb.log_event(f"T{turn} strategist: {bb.goals.notes[:100]}")
            bb.write_memory(
                namespace="strategist",
                key="latest_goal",
                value=bb.goals.as_dict(),
                writer=self.name,
                tags=["goal", "llm_to_tensor"],
            )
        return []

    def _plan(self, ctx: RoleContext) -> GoalVector:
        if self.llm is not None:
            try:
                cached = self.turn_cache.get(ctx)
                if cached is not None:
                    return self._contextualize_goal(cached, ctx)
                plan = self.llm.plan(ctx)
                if plan is not None:
                    normalized = plan.normalized()
                    ctx.blackboard.bump("goal_source.llm")
                    self.turn_cache.put(ctx, normalized)
                    return self._contextualize_goal(normalized, ctx)
                ctx.blackboard.log_event("strategist LLM returned no plan")
                reused = reuse_last_llm_goal(
                    ctx,
                    role_name=self.name,
                    reason="returned no plan",
                    contextualize_goal=self._contextualize_goal,
                    turn_cache=self.turn_cache,
                )
                if reused is not None:
                    return reused
                ctx.blackboard.bump("fallback.invalid_llm")
            except Exception as exc:
                ctx.blackboard.log_event(f"strategist LLM failed: {exc!r}")
                reused = reuse_last_llm_goal(
                    ctx,
                    role_name=self.name,
                    reason=repr(exc),
                    contextualize_goal=self._contextualize_goal,
                    turn_cache=self.turn_cache,
                )
                if reused is not None:
                    return reused
                ctx.blackboard.bump("fallback.invalid_llm")
        ctx.blackboard.bump("goal_source.heuristic")
        fallback = self._contextualize_goal(self._heuristic_plan(ctx), ctx)
        self.turn_cache.put(ctx, fallback)
        ctx.blackboard.bump("llm.cache_store.strategist_fallback")
        return fallback

    def _heuristic_plan(self, ctx: RoleContext) -> GoalVector:
        info = ctx.info
        n_cities = count_entities(info, ctx.observation, "city")
        n_units = count_entities(info, ctx.observation, "unit")
        n_enemies = count_entities(info, ctx.observation, "others_unit")
        relations = ctx.blackboard.foreign_relations or {}
        max_threat = max(
            (getattr(rel, "threat", 0.0) for rel in relations.values()),
            default=0.0,
        )
        g = GoalVector()
        if n_cities < 3:
            g.expansion_weight, g.military_weight = 0.55, 0.15
            g.tech_weight, g.diplomacy_weight = 0.20, 0.10
            g.notes = "early game: settle"
        elif n_enemies > n_units or max_threat >= 0.65:
            g.expansion_weight, g.military_weight = 0.10, 0.55
            g.tech_weight, g.diplomacy_weight = 0.20, 0.15
            g.notes = "threat: deterrence + defense"
        else:
            g.expansion_weight, g.military_weight = 0.25, 0.25
            g.tech_weight, g.diplomacy_weight = 0.35, 0.15
            g.notes = "stable: tech + balanced"
        g.tech_focus = ["Pottery", "Bronze Working", "Currency", "The Wheel"]
        g.build_focus = ["Granary", "Barracks", "Marketplace", "Library"]
        return g.normalized()

    def _contextualize_goal(self, goal: GoalVector, ctx: RoleContext) -> GoalVector:
        info = ctx.info
        g = goal.normalized()
        state = extract_early_game_state(info, ctx.observation, ctx.blackboard)
        if state.turn <= EARLY_GAME_MAX_TURN:
            opening = early_game_context(info, ctx.observation, ctx.blackboard)
            name = opening["selected_opening"]["name"]
            plan = opening_by_name(name)
            if plan is not None:
                ctx.blackboard.bump(f"early_game.opening.{plan.name}")
                blend = opening_blend_for_goal(g, plan, state)
                ctx.blackboard.bump(f"early_game.opening_blend.{_blend_bucket(blend)}")
                if blend < 0.5:
                    ctx.blackboard.bump("early_game.opening_blend.reduced_for_llm_intent")
                g = apply_opening_to_goal(g, plan, state, blend=blend)
        directive_context = emergent_strategy_context(info, ctx.observation, ctx.blackboard)
        directive_name = directive_context["selected_directive"]["name"]
        directive = directive_by_name(directive_name)
        if directive is not None:
            ctx.blackboard.bump(f"strategy.directive.{directive.name}")
            g = apply_directive_to_goal(g, directive)
        return ground_goal_for_gameplay(g.normalized(), ctx)

    def _with_relation_stances(self, goals: GoalVector,
                               ctx: RoleContext) -> GoalVector:
        relations = ctx.blackboard.foreign_relations or {}
        if not relations:
            return goals
        goals.stance = {
            int(player_id): getattr(relation, "stance", "unknown")
            for player_id, relation in relations.items()
        }
        highest = max(relations.values(), key=lambda rel: getattr(rel, "threat", 0.0))
        if getattr(highest, "threat", 0.0) >= 0.35:
            goals.primary_rival_player_id = int(getattr(highest, "player_id"))
        if goals.notes:
            goals.notes = f"{goals.notes}; relations: {relation_summary(relations, limit=2)}"
        return goals.normalized()


def _blend_bucket(blend: float) -> str:
    return f"{int(round(max(0.0, min(1.0, blend)) * 100)):03d}"
