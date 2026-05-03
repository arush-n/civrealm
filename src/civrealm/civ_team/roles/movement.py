"""Movement candidate filters shared by unit executor roles."""
from __future__ import annotations

from typing import Any, List, Optional

from civrealm.civ_team.roles.spatial_memory import (
    estimated_destination,
    recent_unit_positions,
    unit_position,
)


UNIT_MOVEMENT_PREFIXES = ("move ", "goto ")
OPPOSITE_UNIT_MOVES = {
    "move north": "move south",
    "move south": "move north",
    "move east": "move west",
    "move west": "move east",
    "move northeast": "move southwest",
    "move southwest": "move northeast",
    "move northwest": "move southeast",
    "move southeast": "move northwest",
}


def suppress_repeated_unit_move(ctx: Any, actor_id: int,
                                legal: List[str]) -> List[str]:
    """Remove local movement loops while preserving legal alternatives."""
    if len(legal) <= 1:
        return legal
    current_turn = getattr(ctx.blackboard, "turn", None)
    previous = _last_unit_action(ctx, actor_id, turn=current_turn)
    out = legal
    if previous and _is_unit_movement(previous):
        out = _suppress_move(
            ctx,
            actor_id,
            out,
            previous,
            metric="tensor.anti_repeat.suppressed",
            label="anti-repeat",
        )
    last_any_turn = _last_unit_action(ctx, actor_id, turn=None)
    opposite = OPPOSITE_UNIT_MOVES.get(last_any_turn or "")
    if opposite:
        out = _suppress_move(
            ctx,
            actor_id,
            out,
            opposite,
            metric="tensor.anti_backtrack.suppressed",
            label="anti-backtrack",
        )
    out = _suppress_same_turn_used_moves(ctx, actor_id, out)
    return _suppress_recent_tile_revisit(ctx, actor_id, out)


def _suppress_move(ctx: Any,
                   actor_id: int,
                   legal: List[str],
                   blocked: str,
                   *,
                   metric: str,
                   label: str) -> List[str]:
    filtered = [action for action in legal if _norm_action(action) != blocked]
    if len(filtered) == len(legal) or not filtered:
        return legal
    ctx.blackboard.bump(metric)
    ctx.blackboard.log_event(f"{label} suppressed unit:{actor_id}:{blocked}")
    return filtered


def _suppress_same_turn_used_moves(ctx: Any,
                                   actor_id: int,
                                   legal: List[str]) -> List[str]:
    """Prefer movement directions this actor has not already tried this turn."""
    if len(legal) <= 1:
        return legal
    current_turn = getattr(ctx.blackboard, "turn", None)
    used = _same_turn_unit_moves(ctx, actor_id, current_turn)
    if not used:
        return legal
    legal_moves = [action for action in legal if _is_unit_movement(action)]
    unused_moves = [
        action for action in legal_moves
        if _norm_action(action) not in used
    ]
    if not unused_moves:
        return legal
    filtered = [
        action for action in legal
        if not (_is_unit_movement(action) and _norm_action(action) in used)
    ]
    if len(filtered) == len(legal) or not filtered:
        return legal
    ctx.blackboard.bump("tensor.anti_same_turn_path.suppressed")
    ctx.blackboard.log_event(
        f"anti-same-turn-path suppressed unit:{actor_id}:"
        f"{','.join(sorted(used))}"
    )
    return filtered


def _same_turn_unit_moves(ctx: Any,
                          actor_id: int,
                          turn: Optional[int]) -> set[str]:
    if turn is None:
        return set()
    moves: set[str] = set()
    for record in getattr(ctx.blackboard, "interaction_trace", []) or []:
        if record.get("turn") != turn:
            continue
        action = record.get("action") or {}
        if action.get("ctrl_type") != "unit":
            continue
        if str(action.get("actor_id")) != str(actor_id):
            continue
        name = _norm_action(str(action.get("action_name") or ""))
        if _is_unit_movement(name):
            moves.add(name)
    return moves


def _suppress_recent_tile_revisit(ctx: Any,
                                  actor_id: int,
                                  legal: List[str]) -> List[str]:
    if len(legal) <= 1:
        return legal
    current = unit_position(ctx, actor_id)
    if current is None:
        return legal
    recent = set(recent_unit_positions(ctx, actor_id))
    if not recent:
        return legal
    blocked: list[str] = []
    for action in legal:
        destination = estimated_destination(current, action)
        if destination is not None and destination in recent:
            blocked.append(_norm_action(action))
    if not blocked:
        return legal
    filtered = [
        action for action in legal
        if _norm_action(action) not in blocked
    ]
    if not filtered or not any(_is_unit_movement(action) for action in filtered):
        return legal
    ctx.blackboard.bump("tensor.anti_recent_tile_revisit.suppressed")
    ctx.blackboard.log_event(
        f"anti-recent-tile-revisit suppressed unit:{actor_id}:"
        f"{','.join(sorted(blocked))}"
    )
    return filtered


def _last_unit_action(ctx: Any,
                      actor_id: int,
                      turn: Optional[int]) -> Optional[str]:
    for record in reversed(getattr(ctx.blackboard, "interaction_trace", []) or []):
        action = record.get("action") or {}
        if turn is not None and record.get("turn") != turn:
            continue
        if action.get("ctrl_type") != "unit":
            continue
        if str(action.get("actor_id")) != str(actor_id):
            continue
        return _norm_action(str(action.get("action_name") or ""))
    return None


def _is_unit_movement(action_name: str) -> bool:
    return _norm_action(action_name).startswith(UNIT_MOVEMENT_PREFIXES)


def _norm_action(action_name: str) -> str:
    return action_name.lower().replace("_", " ")
