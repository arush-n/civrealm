"""Training-time legal-action proxies for quest objectives.

The functions here are not runtime controllers. They score candidate legal
actions so offline imitation can relabel weak teacher choices toward a declared
quest objective before PPO/self-play is available.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def quest_action_proxy(objective_id: str,
                       ctrl_type: Any,
                       action_name: str,
                       *,
                       goal: Mapping[str, Any] | None = None,
                       strategic_flags: Mapping[str, Any] | None = None,
                       actor_context: Mapping[str, Any] | None = None,
                       legal_actions: Sequence[str] | None = None) -> float:
    """Score how well a legal action serves a quest objective."""

    objective_id = str(objective_id or "score_delta")
    if objective_id == "score_delta":
        return 0.0
    category = _action_category(ctrl_type, action_name)
    norm = _normalize(action_name)
    goal = goal or {}
    strategic_flags = strategic_flags or {}
    actor_context = actor_context or {}
    actor_name = _normalize(
        actor_context.get("unit_name")
        or actor_context.get("unit_type")
        or actor_context.get("name")
    )
    is_settler = "settler" in actor_name
    is_worker = any(k in actor_name for k in ("worker", "engineer"))
    expansion_floor_met = _int(actor_context.get("city_count")) >= 4
    active_worker_order = is_worker and any(
        "cancel order" in _normalize(action) for action in (legal_actions or [])
    )
    military_pressure = _float(goal.get("military")) >= 0.35 or bool(
        strategic_flags.get("need_defense")
    )
    idle_penalty = -0.35 if any(k in norm for k in ("wait", "idle", "sentry", "no orders")) else 0.0
    tile_micro_score = _tile_micro_score(
        objective_id,
        norm,
        actor_context,
        military_pressure=military_pressure,
    )
    if tile_micro_score is not None:
        return tile_micro_score
    if active_worker_order and norm == "keep activity":
        return 0.60
    values = _objective_values(
        objective_id,
        is_settler=is_settler,
        is_worker=is_worker,
        military_pressure=military_pressure,
        expansion_floor_met=expansion_floor_met,
    )
    coinage_penalty = -0.35 if "coinage" in norm and objective_id in {
        "peaceful_expansion",
        "territorial_expansion",
        "fourth_city_first_wonder",
    } else 0.0
    action_bonus = _objective_action_bonus(
        objective_id,
        category,
        norm,
        actor_context,
        is_settler=is_settler,
        expansion_floor_met=expansion_floor_met,
        military_pressure=military_pressure,
    )
    return float(values.get(category, 0.0) + idle_penalty + coinage_penalty + action_bonus)


def _objective_values(objective_id: str,
                      *,
                      is_settler: bool,
                      is_worker: bool,
                      military_pressure: bool,
                      expansion_floor_met: bool) -> dict[str, float]:
    if objective_id == "peaceful_expansion":
        if military_pressure:
            return {
                "settlement": 0.42,
                "city_growth": 0.28,
                "infrastructure": 0.38 if is_worker else 0.06 if is_settler else 0.25,
                "exploration": 0.24 if is_settler else 0.14,
                "research": 0.16,
                "city_economy": 0.08,
                "diplomacy": 0.06,
                "defense": 0.68,
                "city_military": 0.66,
                "economy_policy": 0.0,
                "other": -0.12,
            }
        return {
            "settlement": 1.0,
            "city_growth": 0.82,
            "infrastructure": 0.48 if is_worker else 0.08 if is_settler else 0.30,
            "exploration": 0.55 if is_settler else 0.22,
            "research": 0.18,
            "city_economy": 0.12,
            "diplomacy": 0.06,
            "defense": 0.35 if military_pressure else 0.02,
            "city_military": 0.32 if military_pressure else -0.08,
            "economy_policy": 0.0,
            "other": -0.12,
        }
    if objective_id == "territorial_expansion":
        return {
            "settlement": 0.9,
            "city_growth": 0.65,
            "exploration": 0.58 if is_settler else 0.42,
            "defense": 0.35,
            "city_military": 0.22,
            "infrastructure": 0.40 if is_worker else 0.05 if is_settler else 0.25,
            "research": 0.1,
            "city_economy": 0.05,
            "diplomacy": 0.02,
            "economy_policy": 0.0,
            "other": -0.1,
        }
    if objective_id == "conquest_expansion":
        return {
            "defense": 0.72,
            "city_military": 0.68,
            "exploration": 0.3,
            "settlement": 0.12,
            "city_growth": 0.08,
            "infrastructure": 0.05,
            "research": 0.08,
            "city_economy": 0.0,
            "diplomacy": -0.05,
            "economy_policy": 0.0,
            "other": -0.1,
        }
    if objective_id == "fourth_city_first_wonder":
        if military_pressure:
            return {
                "defense": 0.86,
                "city_military": 0.84,
                "settlement": 0.42,
                "city_growth": 0.35,
                "infrastructure": 0.30 if is_worker else 0.05 if is_settler else 0.20,
                "city_economy": 0.18,
                "exploration": 0.20,
                "research": 0.10,
                "diplomacy": 0.04,
                "economy_policy": 0.0,
                "other": -0.10,
            }
        if expansion_floor_met:
            return {
                "city_economy": 0.78,
                "infrastructure": 0.44 if is_worker else 0.10 if is_settler else 0.30,
                "city_growth": 0.38,
                "settlement": 0.32,
                "exploration": 0.20,
                "research": 0.22,
                "defense": 0.10,
                "city_military": -0.02,
                "diplomacy": 0.08,
                "economy_policy": 0.0,
                "other": -0.10,
            }
        return {
            "settlement": 0.95,
            "city_growth": 0.82,
            "exploration": 0.52 if is_settler else 0.20,
            "infrastructure": 0.42 if is_worker else 0.08 if is_settler else 0.25,
            "city_economy": 0.18,
            "research": 0.12,
            "defense": 0.05,
            "city_military": -0.04,
            "diplomacy": 0.04,
            "economy_policy": 0.0,
            "other": -0.12,
        }
    raise ValueError(f"unknown quest objective {objective_id!r}")


def _action_category(ctrl_type: Any, action_name: str) -> str:
    ctrl = str(ctrl_type or "")
    norm = _normalize(action_name)
    if ctrl == "unit" and "build city" in norm:
        return "settlement"
    if ctrl == "unit" and any(k in norm for k in ("road", "irrigation", "mine", "cultivate", "plant")):
        return "infrastructure"
    if ctrl == "unit" and any(k in norm for k in ("fortify", "sentry", "war", "attack")):
        return "defense"
    if ctrl == "unit" and "move" in norm:
        return "exploration"
    if ctrl == "city" and any(k in norm for k in ("settlers", "workers", "granary")):
        return "city_growth"
    if ctrl == "city" and any(k in norm for k in (
        "marketplace", "library", "coinage", "pyramids", "colossus",
        "great library", "hanging gardens", "oracle", "wonder",
    )):
        return "city_economy"
    if ctrl == "city" and any(k in norm for k in ("warriors", "barracks", "phalanx", "walls")):
        return "city_military"
    if ctrl == "tech":
        return "research"
    if ctrl == "gov":
        return "economy_policy"
    if ctrl in {"dipl", "player"}:
        return "diplomacy"
    return "other"


def _tile_micro_score(objective_id: str,
                      norm_action: str,
                      actor_context: Mapping[str, Any],
                      *,
                      military_pressure: bool) -> float | None:
    if not (
        norm_action.startswith("city work ")
        or norm_action.startswith("city unwork ")
    ):
        return None
    if objective_id not in {
        "peaceful_expansion",
        "territorial_expansion",
        "fourth_city_first_wonder",
    }:
        return -0.12
    plan = actor_context.get("city_plan")
    focus = _normalize(plan.get("focus")) if isinstance(plan, Mapping) else ""
    blocked = actor_context.get("blocked_reasons")
    blocked = blocked if isinstance(blocked, Mapping) else {}
    size = _int(actor_context.get("size") or actor_context.get("population"))
    tile_micro_seen = _int(blocked.get("tile_micro")) > 0
    growth_incubation = focus in {"growth_incubation", "growth incubation"}
    if size <= 1 and growth_incubation and tile_micro_seen and not military_pressure:
        return 0.92
    return -0.10


def _objective_action_bonus(objective_id: str,
                            category: str,
                            norm_action: str,
                            actor_context: Mapping[str, Any],
                            *,
                            is_settler: bool,
                            expansion_floor_met: bool,
                            military_pressure: bool = False) -> float:
    if objective_id != "fourth_city_first_wonder":
        return _route_action_bonus(norm_action, actor_context, is_settler=is_settler)
    bonus = _route_action_bonus(norm_action, actor_context, is_settler=is_settler)
    if "build city" in norm_action and actor_context.get("at_target_site"):
        bonus += 0.24
    if military_pressure and category in {"defense", "city_military"}:
        bonus += 0.46
    if not expansion_floor_met:
        return bonus
    if category == "city_economy":
        if _is_wonder_action(norm_action):
            bonus += 0.45
        elif any(k in norm_action for k in ("marketplace", "library", "bank", "university")):
            bonus -= 0.08
    return bonus


def _route_action_bonus(norm_action: str,
                        actor_context: Mapping[str, Any],
                        *,
                        is_settler: bool) -> float:
    if not is_settler or "move " not in norm_action:
        return 0.0
    current = _xy(actor_context.get("unit_position"))
    target = _xy(actor_context.get("target_position"))
    delta = _move_delta(norm_action)
    if current is None or target is None or delta is None:
        return 0.0
    before = _dist2(current, target)
    after = _dist2((current[0] + delta[0], current[1] + delta[1]), target)
    bonus = 0.0
    if after < before:
        bonus += 0.34
    elif after > before:
        bonus -= 0.34
    if _reverses_last_move(actor_context, norm_action):
        bonus -= 0.28
    return bonus


def _is_wonder_action(norm_action: str) -> bool:
    return any(k in norm_action for k in (
        "wonder",
        "pyramids",
        "colossus",
        "great library",
        "hanging gardens",
        "oracle",
        "lighthouse",
        "great wall",
        "copernicus",
        "magellan",
        "darwin",
        "apollo",
    ))


def _xy(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, Mapping):
        return None
    try:
        return (float(value["x"]), float(value["y"]))
    except (KeyError, TypeError, ValueError):
        return None


def _dist2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _move_delta(norm_action: str) -> tuple[int, int] | None:
    moves = {
        "move northwest": (-1, -1),
        "move north": (0, -1),
        "move northeast": (1, -1),
        "move west": (-1, 0),
        "move east": (1, 0),
        "move southwest": (-1, 1),
        "move south": (0, 1),
        "move southeast": (1, 1),
    }
    for key, value in moves.items():
        if key in norm_action:
            return value
    return None


def _reverses_last_move(actor_context: Mapping[str, Any], norm_action: str) -> bool:
    last = _normalize(actor_context.get("last_move") or actor_context.get("previous_move"))
    opposites = {
        "move northwest": "move southeast",
        "move north": "move south",
        "move northeast": "move southwest",
        "move west": "move east",
        "move east": "move west",
        "move southwest": "move northeast",
        "move south": "move north",
        "move southeast": "move northwest",
    }
    return bool(last and opposites.get(last) and opposites[last] in norm_action)


def _normalize(value: Any) -> str:
    return str(value or "").lower().replace("_", " ").replace("-", " ")


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
