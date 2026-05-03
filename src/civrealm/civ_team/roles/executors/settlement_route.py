"""Map-aware settler routing helpers.

The BC executor is good at identifying settlement/exploration actions, but live
traces show it is weak at choosing the exact movement direction. This module is
an affordance critic: it scores legal move actions against valid city sites and
recent route history without changing the public Freeciv action tuple.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from civrealm.civ_team.roles.spatial_memory import (
    estimated_destination,
    recent_unit_positions,
)


@dataclass(frozen=True)
class SettlementRouteChoice:
    action_name: str
    score: float
    task: dict[str, Any]
    report: dict[str, Any]


def best_settlement_route_choice(
    ctx: Any,
    actor_id: Any,
    legal: Sequence[str],
    tasks: Sequence[dict[str, Any]],
    metadata: Mapping[str, Any],
) -> SettlementRouteChoice | None:
    """Return the best route-aligned settlement action, if enough state exists."""
    task = _best_settlement_task(tasks)
    if task is None:
        return None
    current = _xy_from_mapping(metadata.get("unit_position"))
    if current is None:
        return None
    try:
        priority = float(task.get("priority", 0.0))
    except (TypeError, ValueError):
        priority = 0.0
    if priority <= 0.0:
        return None

    target = _xy_from_mapping(metadata.get("target_position"))
    if target is not None:
        return _choice_toward_target(
            ctx, actor_id, legal, task, priority, current, target
        )
    sites = _valid_city_sites(ctx, current, radius=9)
    if not sites:
        return _fallback_momentum_choice(
            ctx, actor_id, legal, task, priority, current, metadata
        )
    current_best = _best_site_value(current, sites)
    recent = set(recent_unit_positions(ctx, actor_id)) if actor_id is not None else set()
    last_move = _norm(metadata.get("last_move") or "")
    best: SettlementRouteChoice | None = None
    action_scores: list[dict[str, Any]] = []
    for action in legal:
        norm = _norm(action)
        if "build city" in norm or "found city" in norm:
            score = priority * 1.15
            report = {
                "mode": "found_now",
                "current": _point(current),
                "site_count": len(sites),
                "action_scores": [],
            }
        else:
            dest = estimated_destination(current, action)
            if dest is None:
                continue
            dest_value = _best_site_value(dest, sites)
            score = priority * _move_score(
                current_best,
                dest_value,
                dest,
                recent,
                last_move,
                norm,
            )
            report = {
                "mode": "site_value",
                "current": _point(current),
                "destination": _point(dest),
                "best_site": _point(_best_site_for(dest, sites)[0]),
                "current_best_site_value": round(current_best, 4),
                "destination_best_site_value": round(dest_value, 4),
                "site_count": len(sites),
            }
        action_scores.append({
            "action": action,
            "score": round(score, 4),
        })
        if score <= 0:
            continue
        if best is None or score > best.score:
            best = SettlementRouteChoice(action, score, dict(task), report)
    if best is None:
        return None
    top_scores = sorted(
        action_scores,
        key=lambda row: float(row.get("score", 0.0)),
        reverse=True,
    )[:5]
    report = dict(best.report)
    report["action_scores"] = top_scores
    return SettlementRouteChoice(best.action_name, best.score, best.task, report)


def settlement_route_action_score(
    ctx: Any,
    actor_id: Any,
    action_name: str,
    tasks: Sequence[dict[str, Any]],
    metadata: Mapping[str, Any],
) -> float:
    """Score a selected action against the same route critic."""
    choice = best_settlement_route_choice(
        ctx, actor_id, [action_name], tasks, metadata
    )
    return 0.0 if choice is None else float(choice.score)


def _fallback_momentum_choice(
    ctx: Any,
    actor_id: Any,
    legal: Sequence[str],
    task: dict[str, Any],
    priority: float,
    current: tuple[int, int],
    metadata: Mapping[str, Any],
) -> SettlementRouteChoice | None:
    """Keep below-target settlers moving when no map site is known yet."""
    if not _below_target_floor(metadata):
        return None
    last_move = _norm(metadata.get("last_move") or "")
    recent = set(recent_unit_positions(ctx, actor_id)) if actor_id is not None else set()
    scores: list[dict[str, Any]] = []
    best: SettlementRouteChoice | None = None
    for action in legal:
        norm = _norm(action)
        dest = estimated_destination(current, action)
        if dest is None:
            continue
        base = 0.44 if norm == last_move else 0.32
        if dest in recent:
            base -= 0.20
        if _reverses(last_move, norm):
            base -= 0.25
        score = max(0.0, priority * base)
        scores.append({"action": action, "score": round(score, 4)})
        if score <= 0:
            continue
        report = {
            "mode": "fallback_momentum_no_known_site",
            "current": _point(current),
            "destination": _point(dest),
            "last_move": last_move,
            "reason": "no known valid settlement site; preserve route tempo below target city floor",
        }
        if best is None or score > best.score:
            best = SettlementRouteChoice(action, score, dict(task), report)
    if best is None:
        return None
    report = dict(best.report)
    report["action_scores"] = sorted(
        scores,
        key=lambda row: float(row.get("score", 0.0)),
        reverse=True,
    )[:5]
    return SettlementRouteChoice(best.action_name, best.score, best.task, report)


def _choice_toward_target(
    ctx: Any,
    actor_id: Any,
    legal: Sequence[str],
    task: dict[str, Any],
    priority: float,
    current: tuple[int, int],
    target: tuple[int, int],
) -> SettlementRouteChoice | None:
    current_distance = _chebyshev(current, target)
    recent = set(recent_unit_positions(ctx, actor_id)) if actor_id is not None else set()
    best: SettlementRouteChoice | None = None
    scores: list[dict[str, Any]] = []
    for action in legal:
        norm = _norm(action)
        if "build city" in norm or "found city" in norm:
            score = priority * 1.15
            dest = current
        else:
            dest = estimated_destination(current, action)
            if dest is None:
                continue
            next_distance = _chebyshev(dest, target)
            improvement = current_distance - next_distance
            score = priority * max(0.0, 0.62 + 0.18 * improvement)
            if dest in recent:
                score -= priority * 0.35
        scores.append({"action": action, "score": round(score, 4)})
        if score <= 0:
            continue
        report = {
            "mode": "known_target",
            "current": _point(current),
            "target": _point(target),
            "destination": _point(dest),
            "current_distance": current_distance,
            "destination_distance": _chebyshev(dest, target),
        }
        if best is None or score > best.score:
            best = SettlementRouteChoice(action, score, dict(task), report)
    if best is None:
        return None
    report = dict(best.report)
    report["action_scores"] = sorted(
        scores,
        key=lambda row: float(row.get("score", 0.0)),
        reverse=True,
    )[:5]
    return SettlementRouteChoice(best.action_name, best.score, best.task, report)


def _move_score(
    current_best: float,
    dest_value: float,
    destination: tuple[int, int],
    recent: set[tuple[int, int]],
    last_move: str,
    action: str,
) -> float:
    improvement = dest_value - current_best
    score = 0.55 + 0.24 * improvement
    if last_move and action == last_move:
        score += 0.18
    if destination in recent:
        score -= 0.45
    if _reverses(last_move, action):
        score -= 0.30
    return max(0.0, min(1.15, score))


def _valid_city_sites(ctx: Any,
                      current: tuple[int, int],
                      *,
                      radius: int) -> list[tuple[tuple[int, int], float]]:
    cities = _own_city_positions(ctx)
    bounds = _map_bounds(ctx)
    if bounds is None or not cities:
        return []
    width, height = bounds
    sites: list[tuple[tuple[int, int], float]] = []
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            x = current[0] + dx
            y = current[1] + dy
            if x < 0 or y < 0 or x >= width or y >= height:
                continue
            pos = (x, y)
            site_score = _city_site_score(ctx, current, pos, cities)
            if site_score is not None:
                sites.append((pos, site_score))
    return sites


def _city_site_score(
    ctx: Any,
    current: tuple[int, int],
    pos: tuple[int, int],
    cities: Sequence[tuple[int, int]],
) -> float | None:
    nearest_city = min(_chebyshev(pos, city) for city in cities)
    if nearest_city < 3:
        return None
    city_owner = _map_value(ctx, "city_owner", pos)
    if city_owner not in (None, 255, -1):
        return None
    terrain = _map_value(ctx, "terrain", pos)
    if terrain in (None, 255):
        return None
    status = _map_value(ctx, "status", pos)
    score = 0.0
    if status == 2:
        score += 0.35
    elif status == 1:
        score += 0.12
    output = _map_value(ctx, "output", pos)
    if isinstance(output, (list, tuple)) and output:
        score += min(sum(_float(value, 0.0) for value in output[:3]), 8.0) * 0.08
    score += min(nearest_city, 7) * 0.25
    score -= _chebyshev(current, pos) * 0.08
    return score


def _best_site_value(pos: tuple[int, int],
                     sites: Sequence[tuple[tuple[int, int], float]]) -> float:
    return _best_site_for(pos, sites)[1]


def _best_site_for(
    pos: tuple[int, int],
    sites: Sequence[tuple[tuple[int, int], float]],
) -> tuple[tuple[int, int], float]:
    best = sites[0]
    best_value = best[1] - _chebyshev(pos, best[0]) * 0.35
    for site, site_score in sites[1:]:
        value = site_score - _chebyshev(pos, site) * 0.35
        if value > best_value:
            best = (site, site_score)
            best_value = value
    return best[0], best_value


def _best_settlement_task(tasks: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    best: tuple[float, dict[str, Any]] | None = None
    for task in tasks or []:
        categories = {
            str(value) for value in task.get("expected_action_categories", [])
        }
        if "settlement" not in categories:
            continue
        try:
            priority = float(task.get("priority", 0.0))
        except (TypeError, ValueError):
            priority = 0.0
        if best is None or priority > best[0]:
            best = (priority, dict(task))
    return None if best is None else best[1]


def _below_target_floor(metadata: Mapping[str, Any]) -> bool:
    try:
        city_count = int(metadata.get("city_count"))
        target = int(metadata.get("target_city_floor"))
    except (TypeError, ValueError):
        return False
    return city_count < target


def _own_city_positions(ctx: Any) -> list[tuple[int, int]]:
    obs = getattr(ctx, "observation", {}) if isinstance(getattr(ctx, "observation", {}), dict) else {}
    cities = obs.get("city", {}) or {}
    if not isinstance(cities, Mapping):
        return []
    my_player = (getattr(ctx, "info", {}) or {}).get("my_player_id")
    out: list[tuple[int, int]] = []
    for rec in cities.values():
        if not isinstance(rec, Mapping):
            continue
        owner = rec.get("owner")
        if my_player is not None and owner is not None and str(owner) != str(my_player):
            continue
        pos = _xy(rec.get("x"), rec.get("y"))
        if pos is not None:
            out.append(pos)
    return out


def _map_bounds(ctx: Any) -> tuple[int, int] | None:
    section = _map_section(ctx, "status")
    if section is None:
        return None
    shape = getattr(section, "shape", None)
    if shape and len(shape) >= 2:
        return int(shape[0]), int(shape[1])
    try:
        return len(section), len(section[0])
    except (TypeError, IndexError):
        return None


def _map_value(ctx: Any, key: str, pos: tuple[int, int]) -> Any:
    section = _map_section(ctx, key)
    if section is None:
        return None
    x, y = pos
    try:
        return _plain(section[x][y])
    except Exception:
        try:
            return _plain(section[x, y])
        except Exception:
            return None


def _map_section(ctx: Any, key: str) -> Any:
    obs = getattr(ctx, "observation", {}) if isinstance(getattr(ctx, "observation", {}), dict) else {}
    map_state = obs.get("map", {}) if isinstance(obs.get("map", {}), Mapping) else {}
    return map_state.get(key)


def _xy_from_mapping(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, Mapping):
        return None
    return _xy(value.get("x"), value.get("y"))


def _xy(x_value: Any, y_value: Any) -> tuple[int, int] | None:
    try:
        return int(_scalar(x_value)), int(_scalar(y_value))
    except (TypeError, ValueError):
        return None


def _point(pos: tuple[int, int]) -> dict[str, int]:
    return {"x": pos[0], "y": pos[1]}


def _chebyshev(left: tuple[int, int], right: tuple[int, int]) -> int:
    return max(abs(left[0] - right[0]), abs(left[1] - right[1]))


def _reverses(last_move: str, action: str) -> bool:
    opposites = {
        "move north": "move south",
        "move south": "move north",
        "move east": "move west",
        "move west": "move east",
        "move northeast": "move southwest",
        "move southwest": "move northeast",
        "move northwest": "move southeast",
        "move southeast": "move northwest",
    }
    return bool(last_move and opposites.get(last_move) == action)


def _norm(value: Any) -> str:
    return str(value or "").lower().replace("_", " ")


def _float(value: Any, default: float) -> float:
    try:
        return float(_scalar(value))
    except (TypeError, ValueError):
        return default


def _scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def _plain(value: Any) -> Any:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return _scalar(value)
