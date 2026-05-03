"""Unit position and route-context helpers for unit executor policies."""
from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Sequence

from civrealm.civ_team.runtime.domain_model.state_summary import unit_type_name


MOVE_DELTAS = {
    "move north": (0, -1),
    "move south": (0, 1),
    "move east": (1, 0),
    "move west": (-1, 0),
    "move northeast": (1, -1),
    "move northwest": (-1, -1),
    "move southeast": (1, 1),
    "move southwest": (-1, 1),
}


def unit_position(ctx: Any, actor_id: Any) -> Optional[tuple[int, int]]:
    """Read a unit's current x/y from observation or LLM actor records."""
    for source in (
        _unit_record(getattr(ctx, "observation", {}) or {}, actor_id),
        _llm_actor_record(getattr(ctx, "info", {}) or {}, actor_id),
    ):
        pos = _position_from_record(source)
        if pos is not None:
            return pos
    return None


def unit_position_metadata(ctx: Any, actor_id: Any) -> dict[str, Any]:
    pos = unit_position(ctx, actor_id)
    if pos is None:
        return {}
    return {"unit_position": {"x": pos[0], "y": pos[1]}}


def unit_route_context(ctx: Any,
                       actor_id: Any,
                       legal: Sequence[str] | None = None,
                       *,
                       unit_name: str = "") -> dict[str, Any]:
    """Expose live route/pipeline facts used by command-conditioned policies.

    The behavior-cloned settlement executor is trained on route-v7 features.
    Synthetic traces can provide those fields directly; live Freeciv runs need
    them derived from observation, blackboard memory, and legal affordances.
    This helper only adds state features. It does not pick or rewrite actions.
    """
    legal = list(legal or [])
    out = unit_position_metadata(ctx, actor_id)
    current = unit_position(ctx, actor_id)
    last_move = last_unit_movement(ctx, actor_id)
    if last_move:
        out["last_move"] = last_move

    city_count = _environment_city_count(ctx)
    if city_count is not None:
        out["city_count"] = city_count
    target_floor = _target_city_floor(ctx, city_count)
    if target_floor is not None:
        out["target_city_floor"] = target_floor

    name = (unit_name or unit_type_name(
        getattr(ctx, "info", {}) or {},
        getattr(ctx, "observation", {}) or {},
        actor_id,
    )).lower()
    is_settler = "settler" in name or _has_action(legal, ("build city", "found city"))
    if not is_settler:
        return out

    out["in_flight_settlers"] = _count_settlers(ctx)
    out["settler_queue_count"] = _count_settler_queues(ctx)
    gold = _player_gold(ctx)
    if gold is not None:
        out["gold_for_buy"] = gold >= 50.0

    can_found = _has_action(legal, ("build city", "found city"))
    out["at_target_site"] = can_found
    if current is None:
        return out
    if can_found:
        out["target_position"] = {"x": current[0], "y": current[1]}
        out["target_source"] = "legal_found_city"
        return out
    target = _frontier_target_position(ctx, current) if _estimated_targets_enabled() else None
    if target is not None:
        out["target_position"] = {"x": target[0], "y": target[1]}
        out["target_source"] = "estimated_frontier"
    return out


def recent_unit_positions(ctx: Any,
                          actor_id: Any,
                          limit: int = 8) -> list[tuple[int, int]]:
    positions: list[tuple[int, int]] = []
    for record in reversed(getattr(ctx.blackboard, "interaction_trace", []) or []):
        action = record.get("action") or {}
        if action.get("ctrl_type") != "unit":
            continue
        if str(action.get("actor_id")) != str(actor_id):
            continue
        pos = _position_from_record(record.get("actor_context") or {})
        if pos is not None and pos not in positions:
            positions.append(pos)
        if len(positions) >= limit:
            break
    return positions


def last_unit_movement(ctx: Any, actor_id: Any) -> Optional[str]:
    """Return the last movement action for an actor from the trace ledger."""
    for record in reversed(getattr(ctx.blackboard, "interaction_trace", []) or []):
        action = record.get("action") or {}
        if action.get("ctrl_type") != "unit":
            continue
        if str(action.get("actor_id")) != str(actor_id):
            continue
        name = _norm_action(str(action.get("action_name") or ""))
        if name.startswith(("move ", "goto ")):
            return name
    return None


def estimated_destination(position: tuple[int, int],
                          action_name: str) -> Optional[tuple[int, int]]:
    delta = MOVE_DELTAS.get(_norm_action(action_name))
    if delta is None:
        return None
    return position[0] + delta[0], position[1] + delta[1]


def _position_from_record(record: Any) -> Optional[tuple[int, int]]:
    if not isinstance(record, dict):
        return None
    nested = record.get("unit_position")
    if isinstance(nested, dict):
        pos = _xy(nested.get("x"), nested.get("y"))
        if pos is not None:
            return pos
    if isinstance(nested, (list, tuple)) and len(nested) >= 2:
        pos = _xy(nested[0], nested[1])
        if pos is not None:
            return pos
    return _xy(record.get("x"), record.get("y"))


def _unit_record(observation: Any, actor_id: Any) -> dict[str, Any]:
    obs = observation if isinstance(observation, dict) else {}
    units = obs.get("unit", {}) or {}
    if actor_id in units and isinstance(units[actor_id], dict):
        return units[actor_id]
    actor_key = str(actor_id)
    return units.get(actor_key, {}) if isinstance(units.get(actor_key), dict) else {}


def _llm_actor_record(info: Any, actor_id: Any) -> dict[str, Any]:
    raw = info if isinstance(info, dict) else {}
    units = ((raw.get("llm_info") or {}).get("unit") or {})
    if actor_id in units and isinstance(units[actor_id], dict):
        return units[actor_id]
    actor_key = str(actor_id)
    return units.get(actor_key, {}) if isinstance(units.get(actor_key), dict) else {}


def _environment_city_count(ctx: Any) -> Optional[int]:
    frame = getattr(ctx.blackboard, "environment_frame", {}) or {}
    facts = frame.get("facts") if isinstance(frame, Mapping) else {}
    value = facts.get("cities") if isinstance(facts, Mapping) else None
    if value is None:
        value = len(_own_city_records(ctx))
    try:
        return int(_scalar(value))
    except (TypeError, ValueError):
        return None


def _target_city_floor(ctx: Any, city_count: Optional[int]) -> Optional[int]:
    frame = getattr(ctx.blackboard, "environment_frame", {}) or {}
    facts = frame.get("facts") if isinstance(frame, Mapping) else {}
    raw = facts.get("target_city_floor") if isinstance(facts, Mapping) else None
    try:
        floor = int(_scalar(raw))
    except (TypeError, ValueError):
        floor = 0
    goal = getattr(ctx.blackboard, "goals", None)
    goal_dict = goal.as_dict() if hasattr(goal, "as_dict") else {}
    expansion = _float(goal_dict.get("expansion", 0.0), 0.0)
    focus_text = " ".join(str(v).lower() for v in goal_dict.get("build_focus", []) or [])
    turn = _int((getattr(ctx, "info", {}) or {}).get("turn", getattr(ctx.blackboard, "turn", 0)), 0)
    if city_count is not None and city_count >= 3 and turn >= 20:
        if expansion >= 0.45 or "settler" in focus_text:
            floor = max(floor, 5)
    return floor or None


def _count_settlers(ctx: Any) -> int:
    count = 0
    for unit_id in _unit_ids(ctx):
        name = unit_type_name(
            getattr(ctx, "info", {}) or {},
            getattr(ctx, "observation", {}) or {},
            unit_id,
        ).lower()
        if "settler" in name:
            count += 1
    return count


def _count_settler_queues(ctx: Any) -> int:
    count = 0
    for city_id in _own_city_records(ctx):
        if "settler" in _current_city_production(ctx, city_id).lower():
            count += 1
    return count


def _frontier_target_position(ctx: Any,
                              current: tuple[int, int]) -> Optional[tuple[int, int]]:
    cities = list(_own_city_positions(ctx))
    if not cities:
        return None
    bounds = _map_bounds(ctx)
    if bounds is None:
        return _fallback_frontier_target(current, cities)
    width, height = bounds
    best: tuple[float, tuple[int, int]] | None = None
    radius = 6
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            x = current[0] + dx
            y = current[1] + dy
            if x < 0 or y < 0 or x >= width or y >= height:
                continue
            candidate = (x, y)
            score = _frontier_score(ctx, current, candidate, cities)
            if best is None or score > best[0]:
                best = (score, candidate)
    return best[1] if best is not None else _fallback_frontier_target(current, cities)


def _frontier_score(ctx: Any,
                    current: tuple[int, int],
                    candidate: tuple[int, int],
                    cities: Sequence[tuple[int, int]]) -> float:
    nearest_city = min(_chebyshev(candidate, city) for city in cities)
    city_owner = _map_value(ctx, "city_owner", candidate)
    if nearest_city < 3 or city_owner not in (None, 255, -1):
        return -1_000_000.0
    travel = _chebyshev(current, candidate)
    score = 0.0
    score += min(nearest_city, 6) * 0.45
    score -= travel * 0.08
    status = _map_value(ctx, "status", candidate)
    if status == 2:
        score += 0.35
    elif status == 1:
        score += 0.12
    terrain = _map_value(ctx, "terrain", candidate)
    if terrain in (None, 255):
        score -= 0.8
    output = _map_value(ctx, "output", candidate)
    if isinstance(output, (list, tuple)) and output:
        score += min(sum(_float(value, 0.0) for value in output[:3]), 8.0) * 0.05
    return score


def _fallback_frontier_target(current: tuple[int, int],
                              cities: Sequence[tuple[int, int]]) -> tuple[int, int]:
    cx = sum(city[0] for city in cities) / max(len(cities), 1)
    cy = sum(city[1] for city in cities) / max(len(cities), 1)
    dx = _sign(current[0] - cx)
    dy = _sign(current[1] - cy)
    if dx == 0 and dy == 0:
        dx = 1
    return current[0] + dx * 4, current[1] + dy * 4


def _unit_ids(ctx: Any) -> set[Any]:
    ids: set[Any] = set()
    obs = getattr(ctx, "observation", {}) if isinstance(getattr(ctx, "observation", {}), dict) else {}
    units = obs.get("unit", {}) or {}
    if isinstance(units, Mapping):
        ids.update(units.keys())
    llm_units = (((getattr(ctx, "info", {}) or {}).get("llm_info") or {}).get("unit") or {})
    if isinstance(llm_units, Mapping):
        for key, value in llm_units.items():
            if isinstance(value, Mapping):
                ids.add(key)
        unit_dict = llm_units.get("unit_dict", {})
        if isinstance(unit_dict, Mapping):
            for key in unit_dict:
                parts = str(key).split()
                if parts and parts[-1].isdigit():
                    ids.add(int(parts[-1]))
    return ids


def _own_city_records(ctx: Any) -> dict[Any, Mapping[str, Any]]:
    obs = getattr(ctx, "observation", {}) if isinstance(getattr(ctx, "observation", {}), dict) else {}
    cities = obs.get("city", {}) or {}
    if not isinstance(cities, Mapping):
        return {}
    my_player = (getattr(ctx, "info", {}) or {}).get("my_player_id")
    out: dict[Any, Mapping[str, Any]] = {}
    for city_id, rec in cities.items():
        if not isinstance(rec, Mapping):
            continue
        owner = rec.get("owner")
        if my_player is None or owner is None or str(owner) == str(my_player):
            out[city_id] = rec
    return out


def _own_city_positions(ctx: Any) -> list[tuple[int, int]]:
    positions: list[tuple[int, int]] = []
    for rec in _own_city_records(ctx).values():
        pos = _position_from_record(dict(rec))
        if pos is not None:
            positions.append(pos)
    return positions


def _current_city_production(ctx: Any, city_id: Any) -> str:
    llm_info = (((getattr(ctx, "info", {}) or {}).get("llm_info") or {}).get("city") or {})
    actor = llm_info.get(city_id) or llm_info.get(str(city_id)) or {}
    observations = actor.get("observations", {}) if isinstance(actor, Mapping) else {}
    return str(observations.get("producing") or "")


def _player_gold(ctx: Any) -> Optional[float]:
    frame = getattr(ctx.blackboard, "environment_frame", {}) or {}
    facts = frame.get("facts") if isinstance(frame, Mapping) else {}
    if isinstance(facts, Mapping) and facts.get("gold") is not None:
        return _float(facts.get("gold"), 0.0)
    obs = getattr(ctx, "observation", {}) if isinstance(getattr(ctx, "observation", {}), dict) else {}
    player = obs.get("player", {}) or {}
    my_player = (getattr(ctx, "info", {}) or {}).get("my_player_id")
    rec = player.get(my_player) or player.get(str(my_player)) or {}
    return _float(rec.get("gold"), 0.0) if isinstance(rec, Mapping) and rec.get("gold") is not None else None


def _map_bounds(ctx: Any) -> Optional[tuple[int, int]]:
    status = _map_section(ctx, "status")
    if status is None:
        return None
    try:
        return len(status), len(status[0])
    except (TypeError, IndexError):
        shape = getattr(status, "shape", None)
        if shape and len(shape) >= 2:
            return int(shape[0]), int(shape[1])
    return None


def _map_value(ctx: Any, key: str, position: tuple[int, int]) -> Any:
    section = _map_section(ctx, key)
    if section is None:
        return None
    x, y = position
    try:
        return _to_plain(section[x][y])
    except Exception:
        try:
            return _to_plain(section[x, y])
        except Exception:
            return None


def _map_section(ctx: Any, key: str) -> Any:
    obs = getattr(ctx, "observation", {}) if isinstance(getattr(ctx, "observation", {}), dict) else {}
    map_state = obs.get("map", {}) if isinstance(obs.get("map", {}), Mapping) else {}
    return map_state.get(key)


def _has_action(legal: Sequence[str], needles: Sequence[str]) -> bool:
    text = " ".join(str(action).lower().replace("_", " ") for action in legal)
    return any(needle in text for needle in needles)


def _estimated_targets_enabled() -> bool:
    value = os.environ.get("CIVTEAM_ENABLE_ESTIMATED_SETTLER_TARGET", "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _chebyshev(left: tuple[int, int], right: tuple[int, int]) -> int:
    return max(abs(left[0] - right[0]), abs(left[1] - right[1]))


def _sign(value: float) -> int:
    return 1 if value > 0 else (-1 if value < 0 else 0)


def _int(value: Any, default: int) -> int:
    try:
        return int(_scalar(value))
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float) -> float:
    try:
        return float(_scalar(value))
    except (TypeError, ValueError):
        return default


def _xy(x_value: Any, y_value: Any) -> Optional[tuple[int, int]]:
    try:
        return int(_scalar(x_value)), int(_scalar(y_value))
    except (TypeError, ValueError):
        return None


def _scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (list, tuple)) and value:
        return _scalar(value[0])
    return value


def _to_plain(value: Any) -> Any:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    return _scalar(value)


def _norm_action(action_name: str) -> str:
    return str(action_name or "").lower().replace("_", " ")
