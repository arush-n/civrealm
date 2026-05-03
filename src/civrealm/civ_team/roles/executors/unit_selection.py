"""Task-board alignment helpers for unit executor policies."""
from __future__ import annotations

from typing import Any, List

from civrealm.civ_team.interaction import ActionDecision
from civrealm.civ_team.roles.executors.settlement_route import (
    best_settlement_route_choice,
    settlement_route_action_score,
)

def task_driven_engineer_action(legal: List[str],
                                tasks: List[dict]) -> tuple[str, dict] | None:
    best = _task_driven_engineer_action_with_score(legal, tasks)
    if best is None:
        return None
    _, action_name, task = best
    return action_name, task


def repair_engineer_task_alignment(ctx: Any,
                                   actor_id: Any,
                                   decision: ActionDecision,
                                   legal: List[str],
                                   tasks: List[dict],
                                   tensor_agent: str) -> ActionDecision:
    """Repair tensor choices that contradict their active task-board affordance.

    The tensor policy still owns the decision source; repairs are trace-visible.
    """
    if decision.action_name is None:
        return decision
    best = _task_driven_engineer_action_with_score(legal, tasks)
    route_choice = best_settlement_route_choice(
        ctx,
        actor_id,
        legal,
        tasks,
        decision.metadata,
    )
    if route_choice is None and _authoritative_route_context(decision):
        decision.metadata["settlement_route_evaluation"] = {
            "available": False,
            "reason": "no target or valid settlement route choice",
        }
    route_report = None
    repair_kind = "task_alignment_repair"
    route_authoritative = (
        route_choice is not None
        and _authoritative_settlement_route(decision, route_choice.action_name)
    )
    if route_choice is not None:
        decision.metadata["settlement_route_evaluation"] = {
            "recommended_action": route_choice.action_name,
            "score": round(float(route_choice.score), 4),
            "report": route_choice.report,
        }
    if route_choice is not None and (
        route_authoritative or best is None or route_choice.score > best[0]
    ):
        best = (route_choice.score, route_choice.action_name, route_choice.task)
        route_report = route_choice.report
        repair_kind = "route_alignment_repair"
    if best is None:
        return decision
    best_score, best_action, task = best
    if route_report is None:
        selected_score = engineer_action_task_fit(decision.action_name, tasks)
    else:
        selected_score = settlement_route_action_score(
            ctx,
            actor_id,
            decision.action_name,
            tasks,
            decision.metadata,
        )
    repair_margin = 0.005 if route_authoritative else (
        0.05 if route_report is not None else 0.20
    )
    if best_action == decision.action_name or best_score < selected_score + repair_margin:
        return decision
    metadata = dict(decision.metadata)
    repair = {
        "original_action": decision.action_name,
        "repaired_action": best_action,
        "selected_task_fit": round(selected_score, 4),
        "best_task_fit": round(best_score, 4),
        "task_id": task.get("task_id"),
        "tensor_agent": tensor_agent,
        "task_categories": list(task.get("expected_action_categories") or []),
    }
    if route_report is not None:
        repair["route_report"] = route_report
    metadata[repair_kind] = repair
    if hasattr(ctx.blackboard, "bump"):
        metric_kind = (
            "route_alignment_repaired"
            if repair_kind == "route_alignment_repair"
            else "task_alignment_repaired"
        )
        ctx.blackboard.bump(f"tensor.{metric_kind}.{tensor_agent}")
    if hasattr(ctx.blackboard, "log_event"):
        ctx.blackboard.log_event(
            f"{repair_kind.replace('_', '-')} repaired {tensor_agent}: "
            f"{decision.action_name} -> {best_action}"
        )
    return ActionDecision(
        best_action,
        max(float(decision.score), 0.72),
        decision.source,
        f"{decision.reason}; {repair_kind}",
        metadata,
    )


def engineer_action_task_fit(action_name: str,
                             tasks: List[dict]) -> float:
    action = _norm(action_name)
    best = 0.0
    for task in tasks or []:
        categories = {str(value) for value in task.get("expected_action_categories", [])}
        try:
            priority = float(task.get("priority", 0.0))
        except (TypeError, ValueError):
            priority = 0.0
        best = max(best, priority * engineer_action_fit(action, categories))
    return best


def engineer_action_fit(action: str, categories: set[str]) -> float:
    score = 0.0
    if "settlement" in categories:
        if "build city" in action:
            score = max(score, 1.0)
        elif action.startswith(("goto", "move")):
            score = max(score, 0.45)
    if "infrastructure" in categories or "city_health" in categories:
        if any(token in action for token in ("build road", "irrigation", "mine", "transform", "cultivate", "plant")):
            score = max(score, 0.85)
        elif action.startswith(("goto", "move")):
            score = max(score, 0.30)
    if "exploration" in categories:
        if "auto explore" in action or action == "explore":
            score = max(score, 0.90)
        elif action.startswith(("goto", "move")):
            score = max(score, 0.50)
    if "defense" in categories and any(token in action for token in ("fortify", "sentry", "goto", "move")):
        score = max(score, 0.40)
    return score


def _authoritative_settlement_route(decision: ActionDecision,
                                    route_action: str) -> bool:
    """Let route scoring break generic task ties for weak settler moves."""
    action = _norm(decision.action_name or "")
    if decision.action_name == route_action or not action.startswith(("move ", "goto ")):
        return False
    metadata = decision.metadata or {}
    if not _authoritative_route_context(decision):
        return False
    try:
        score = float(decision.score)
    except (TypeError, ValueError):
        score = 1.0
    return score <= 0.20


def _authoritative_route_context(decision: ActionDecision) -> bool:
    metadata = decision.metadata or {}
    try:
        city_count = int(metadata.get("city_count"))
        target = int(metadata.get("target_city_floor"))
    except (TypeError, ValueError):
        return False
    return (
        city_count < target
        and str(metadata.get("tensor_agent") or "") == "settlement_executor"
    )


def _task_driven_engineer_action_with_score(legal: List[str],
                                            tasks: List[dict]) -> tuple[float, str, dict] | None:
    best: tuple[float, str, dict] | None = None
    for task in tasks or []:
        categories = {str(value) for value in task.get("expected_action_categories", [])}
        try:
            priority = float(task.get("priority", 0.0))
        except (TypeError, ValueError):
            priority = 0.0
        for action in legal:
            score = priority * engineer_action_fit(_norm(action), categories)
            if score <= 0:
                continue
            if best is None or score > best[0]:
                best = (score, action, task)
    return best


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")
