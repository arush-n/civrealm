"""Strategist recovery helpers for small-model runtime failures."""
from typing import Callable, Optional

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.roles.base import RoleContext


Contextualizer = Callable[[GoalVector, RoleContext], GoalVector]


def reuse_last_llm_goal(ctx: RoleContext,
                        *,
                        role_name: str,
                        reason: str,
                        contextualize_goal: Contextualizer,
                        turn_cache: object) -> Optional[GoalVector]:
    """Reuse the last model-owned goal instead of hiding a heuristic fallback."""
    bb = ctx.blackboard
    if float(bb.metrics.get("goal_source.llm", 0.0)) <= 0.0:
        return None
    reused = contextualize_goal(bb.goals.normalized(), ctx)
    if hasattr(turn_cache, "put"):
        turn_cache.put(ctx, reused)
    bb.bump("goal_source.llm_stale_reuse")
    bb.bump("llm.reuse_last_valid.strategist")
    bb.bump("llm.cache_store.strategist_reuse")
    bb.log_event(
        "strategist reused last valid LLM goal after local model failure: "
        f"{reason}"
    )
    bb.write_memory(
        namespace="strategist",
        key=f"turn:{ctx.info.get('turn', bb.turn)}:llm_reuse",
        value={
            "reason": reason,
            "goal": reused.as_dict(),
        },
        writer=role_name,
        tags=["goal", "llm_reuse", "model_continuity"],
    )
    return reused


def goal_output_text(goal: GoalVector) -> str:
    """Compact public text derived only from the LLM's final GoalVector."""
    focus = []
    if goal.tech_focus:
        focus.append(f"tech_focus={', '.join(goal.tech_focus[:4])}")
    if goal.build_focus:
        focus.append(f"build_focus={', '.join(goal.build_focus[:4])}")
    if goal.primary_rival_player_id is not None:
        focus.append(f"primary_rival={goal.primary_rival_player_id}")
    suffix = "; " + "; ".join(focus) if focus else ""
    return (
        "GoalVector "
        f"expansion={goal.expansion_weight:.2f}, "
        f"military={goal.military_weight:.2f}, "
        f"tech={goal.tech_weight:.2f}, "
        f"diplomacy={goal.diplomacy_weight:.2f}; "
        f"notes={goal.notes or '(none)'}"
        f"{suffix}"
    )
