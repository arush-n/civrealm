"""Goal-attainment reward shaping for LLM-conditioned tensor training."""
from __future__ import annotations

from typing import Any, Mapping, Tuple

from civrealm.civ_team.runtime.domain_model.state_summary import count_entities


def goal_attainment_bonus(before_obs: Any,
                          before_info: Mapping[str, Any] | None,
                          after_obs: Any,
                          after_info: Mapping[str, Any] | None,
                          goal: Any,
                          *,
                          action: Tuple[str, Any, str] | None = None,
                          max_abs: float = 1.0) -> float:
    """Return a bounded scalar bonus for satisfying the current GoalVector.

    This is intentionally a shaping term, not the task reward. The objective is
    to close the LLM-to-tensor loop during PPO so high-level goals become
    trainable signals while keeping ablations easy.
    """
    before_info = dict(before_info or {})
    after_info = dict(after_info or {})
    action_text = str(action[2] if action and len(action) >= 3 else "").lower()
    ctrl_type = str(action[0] if action and len(action) >= 1 else "")

    city_delta = _count(after_info, after_obs, "city") - _count(before_info, before_obs, "city")
    unit_delta = _count(after_info, after_obs, "unit") - _count(before_info, before_obs, "unit")
    enemy_delta = _count(after_info, after_obs, "others_unit") - _count(before_info, before_obs, "others_unit")
    tech_delta = _tech_count(after_info, after_obs) - _tech_count(before_info, before_obs)

    expansion = (
        2.0 * max(city_delta, 0)
        + 0.20 * max(unit_delta, 0)
        + (0.15 if "build city" in action_text or "settler" in action_text else 0.0)
        - 0.35 * max(-city_delta, 0)
    )
    military = (
        0.65 * max(-enemy_delta, 0)
        + 0.20 * max(unit_delta, 0)
        + (0.15 if any(token in action_text for token in ("fortify", "sentry", "warrior", "barracks", "walls")) else 0.0)
        - 0.25 * max(-unit_delta, 0)
    )
    tech = (
        0.75 * max(tech_delta, 0)
        + (0.20 if ctrl_type == "tech" or "research" in action_text or "tech goal" in action_text else 0.0)
    )
    diplomacy = (
        0.20 if ctrl_type in {"dipl", "player"} or "treaty" in action_text or "diplomacy" in action_text else 0.0
    )
    score = (
        _goal_weight(goal, "expansion") * expansion
        + _goal_weight(goal, "military") * military
        + _goal_weight(goal, "tech") * tech
        + _goal_weight(goal, "diplomacy") * diplomacy
    )
    return max(-abs(max_abs), min(abs(max_abs), float(score)))


def _count(info: Mapping[str, Any], observation: Any, field: str) -> int:
    try:
        return int(count_entities(dict(info), observation, field))
    except (KeyError, TypeError, ValueError):
        return 0


def _tech_count(info: Mapping[str, Any], observation: Any) -> int:
    obs = observation if isinstance(observation, dict) else {}
    for key in ("tech", "research", "advance", "advances"):
        value = obs.get(key)
        if hasattr(value, "__len__") and not isinstance(value, str):
            return len(value)
    for key in ("tech_count", "known_tech_count", "research_count"):
        if key in info:
            return _int(info.get(key), 0)
    return 0


def _goal_weight(goal: Any, name: str) -> float:
    if isinstance(goal, Mapping):
        return _float(goal.get(name, goal.get(f"{name}_weight", 0.0)), 0.0)
    return _float(getattr(goal, f"{name}_weight", 0.0), 0.0)


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
