"""Governor city-action task-fit scoring helpers."""
from __future__ import annotations

from typing import Any, List


def best_task_driven_governor_action(
    legal: List[str],
    tasks: List[dict],
    *,
    actor_context: dict[str, Any] | None = None,
) -> tuple[float, str, dict] | None:
    """Return the highest-scoring legal city action implied by task pressure."""
    best: tuple[float, str, dict] | None = None
    for task in tasks or []:
        try:
            priority = float(task.get("priority", 0.0))
        except (TypeError, ValueError):
            priority = 0.0
        for action in legal:
            score = priority * _governor_task_action_fit(
                _norm(action),
                task,
                actor_context=actor_context,
            )
            if score <= 0:
                continue
            if best is None or score > best[0]:
                best = (score, action, task)
    return best


def governor_action_task_fit(
    action_name: str,
    tasks: List[dict],
    *,
    actor_context: dict[str, Any] | None = None,
) -> float:
    """Return the best task-weighted fit for one governor action."""
    action = _norm(action_name)
    best = 0.0
    for task in tasks or []:
        try:
            priority = float(task.get("priority", 0.0))
        except (TypeError, ValueError):
            priority = 0.0
        best = max(
            best,
            priority * _governor_task_action_fit(
                action,
                task,
                actor_context=actor_context,
            ),
        )
    return best


def governor_action_fit(action: str, categories: set[str]) -> float:
    """Return how well a normalized city action matches task categories."""
    if "produce" not in action and "buy production" not in action:
        return 0.0
    score = 0.0
    checks = (
        ("city_growth", ("settlers", "workers", "granary"), 1.0),
        ("city_health", ("granary", "temple", "aqueduct", "sewer", "hospital"), 0.85),
        ("city_military", ("warriors", "phalanx", "barracks", "walls", "city walls"), 0.90),
        ("city_economy", ("library", "marketplace", "granary", "coinage"), 0.80),
    )
    category_text = " ".join(categories)
    for category, tokens, value in checks:
        if category in category_text and any(token in action for token in tokens):
            score = max(score, value)
    if "defense" in categories and any(
        token in action for token in ("warriors", "phalanx", "barracks", "walls")
    ):
        score = max(score, 0.90)
    if "research" in categories and any(
        token in action for token in ("library", "marketplace", "granary", "coinage")
    ):
        score = max(score, 0.80)
    return score


def _governor_task_action_fit(
    action: str,
    task: dict,
    *,
    actor_context: dict[str, Any] | None = None,
) -> float:
    categories = {
        str(value) for value in task.get("expected_action_categories", [])
    }
    base = governor_action_fit(action, categories)
    task_text = _norm(
        " ".join([
            str(task.get("objective") or ""),
            str(task.get("directive") or ""),
            " ".join(categories),
        ])
    )
    if _is_next_city_task(task_text):
        queue_age = _queue_age(actor_context or {})
        queue_completion_candidate = bool(
            (actor_context or {}).get("queue_completion_candidate")
        )
        slow_queue = bool((actor_context or {}).get("stage2_slow_settler_queue"))
        production = _norm(
            (actor_context or {}).get("effective_production")
            or (actor_context or {}).get("current_production")
            or ""
        )
        if (
            "buy production" in action
            and (queue_completion_candidate or "settler" in production)
            and (slow_queue or queue_age >= 8)
        ):
            return 1.25
        if "produce settlers" in action:
            return 1.10
        if "buy production" in action and "settler" in production:
            return 1.05
        if "produce workers" in action:
            return 0.85
        if "produce granary" in action or "produce aqueduct" in action:
            return min(max(base, 0.55), 0.65)
    return base


def _is_next_city_task(task_text: str) -> bool:
    return any(
        token in task_text
        for token in (
            "next city",
            "increase city count",
            "settler",
            "settlers",
        )
    )


def _queue_age(actor_context: dict[str, Any]) -> int:
    try:
        return int(actor_context.get("stage2_settler_queue_age_turns") or 0)
    except (TypeError, ValueError):
        return 0


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")
