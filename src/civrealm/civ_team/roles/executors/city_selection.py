"""City-production scoring helpers shared by governor executors."""
from __future__ import annotations

from typing import Any, List

from civrealm.civ_team.interaction import ActionDecision
from civrealm.civ_team.roles.executors.city_task_fit import (
    best_task_driven_governor_action,
    governor_action_fit,
    governor_action_task_fit,
)


def task_driven_governor_action(legal: List[str],
                                tasks: List[dict]) -> tuple[str, dict] | None:
    """Choose the best legal action implied by tensor task-board categories."""
    best = best_task_driven_governor_action(legal, tasks)
    return None if best is None else (best[1], best[2])


def repair_governor_task_alignment(ctx: Any,
                                   decision: ActionDecision,
                                   legal: List[str],
                                   tasks: List[dict],
                                   tensor_agent: str) -> ActionDecision:
    """Repair tensor city choices that contradict the active task board.

    The governor policy remains the source of the proposal; this only applies a
    dynamic affordance check from the current government/tensor task board. It
    prevents learned executors from drifting into compounding builds while the
    higher-level plan still needs concrete settler/defense/economy output.
    """
    if decision.action_name is None:
        return decision
    actor_context = (
        decision.metadata.get("actor_context")
        if isinstance(decision.metadata, dict)
        else {}
    )
    best = best_task_driven_governor_action(
        legal,
        tasks,
        actor_context=actor_context if isinstance(actor_context, dict) else None,
    )
    if best is None:
        return decision
    best_score, best_action, task = best
    selected_score = governor_action_task_fit(
        decision.action_name,
        tasks,
        actor_context=actor_context if isinstance(actor_context, dict) else None,
    )
    if best_action == decision.action_name or best_score < selected_score + 0.20:
        return decision
    metadata = dict(decision.metadata)
    metadata["task_alignment_repair"] = {
        "original_action": decision.action_name,
        "repaired_action": best_action,
        "selected_task_fit": round(selected_score, 4),
        "best_task_fit": round(best_score, 4),
        "task_id": task.get("task_id"),
        "tensor_agent": task.get("tensor_agent", tensor_agent),
        "task_categories": list(task.get("expected_action_categories") or []),
    }
    if task.get("tensor_agent"):
        metadata["tensor_agent"] = task.get("tensor_agent")
        metadata["tensor_parent_role"] = task.get("role", metadata.get("tensor_parent_role"))
    if hasattr(ctx.blackboard, "bump"):
        ctx.blackboard.bump(f"tensor.task_alignment_repaired.{tensor_agent}")
    if hasattr(ctx.blackboard, "log_event"):
        ctx.blackboard.log_event(
            f"task-alignment repaired {tensor_agent}: "
            f"{decision.action_name} -> {best_action}"
        )
    return ActionDecision(
        best_action,
        max(float(decision.score), 0.74),
        decision.source,
        f"{decision.reason}; task_alignment_repair",
        metadata,
    )
