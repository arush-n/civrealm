"""Milestone ledger for long-horizon CivTeam plans."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

from civrealm.civ_team.blackboard import GoalVector


def update_plan_ledger(previous: Mapping[str, Any] | None,
                       goal: GoalVector,
                       counts: Mapping[str, int],
                       turn: int,
                       check_cadence: int = 5) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    milestones = [
        dict(row) for row in (previous or {}).get("milestones", [])
        if isinstance(row, Mapping)
    ]
    if not milestones or not any(row.get("status") == "planned" for row in milestones):
        milestones.extend(_new_milestones(goal, counts, turn))
    signals: List[Dict[str, Any]] = []
    for row in milestones:
        if row.get("status") != "planned":
            continue
        last_checked = int(row.get("last_checked_turn", row.get("created_turn", turn)) or turn)
        if turn < int(row.get("due_turn", turn)) and turn - last_checked < check_cadence:
            continue
        value = _metric_value(row.get("metric", ""), counts, goal)
        row["last_checked_turn"] = turn
        row["last_value"] = value
        if _milestone_met(row, value):
            row["status"] = "hit"
            row["signal"] = f"Hit {row.get('description')} with value {value}."
            signals.append({"milestone_id": row["id"], "status": "hit", "value": value})
        elif turn >= int(row.get("due_turn", turn)):
            row["status"] = "missed"
            row["signal"] = f"Missed {row.get('description')}; value was {value}."
            signals.append({"milestone_id": row["id"], "status": "missed", "value": value})
        else:
            row["signal"] = f"Checkpoint pending; value is {value}."
    return {
        "kind": "civteam.plan_ledger.v1",
        "last_updated_turn": turn,
        "check_cadence": check_cadence,
        "active_count": sum(1 for row in milestones if row.get("status") == "planned"),
        "signals": signals[-6:],
        "milestones": milestones[-16:],
    }, signals


def revoke_commitment(ledger: Mapping[str, Any],
                      commitment_id: str,
                      reason: str,
                      turn: int) -> Dict[str, Any]:
    """Return a copy of the ledger with one milestone explicitly revoked."""
    out = dict(ledger or {})
    milestones = []
    for row in out.get("milestones", []) or []:
        item = dict(row)
        if str(item.get("id")) == str(commitment_id):
            item.update({"status": "revoked", "revoked_turn": turn, "revoke_reason": reason})
        milestones.append(item)
    out["milestones"] = milestones
    out["last_updated_turn"] = turn
    return out


def dominant_domain(goal: GoalVector) -> Tuple[str, float]:
    weights = {
        "expansion": goal.expansion_weight,
        "military": goal.military_weight,
        "tech": goal.tech_weight,
        "diplomacy": goal.diplomacy_weight,
    }
    domain = max(weights, key=weights.get)
    return domain, float(weights[domain])


def _new_milestones(goal: GoalVector,
                    counts: Mapping[str, int],
                    turn: int) -> List[Dict[str, Any]]:
    domain, _ = dominant_domain(goal)
    items: List[Dict[str, Any]] = []
    if domain == "expansion" or counts.get("city", 0) < 3:
        target = max(3, int(counts.get("city", 0)) + 1)
        items.append(_milestone("city_count", ">=", target, turn + 20, turn, f"reach {target} cities"))
    if domain == "military" or counts.get("others_unit", 0) > 0:
        target = max(2, int(counts.get("city", 0)) + 1, int(counts.get("unit", 0)))
        items.append(_milestone("unit_count", ">=", target, turn + 15, turn, f"field at least {target} units"))
    if domain == "tech" or goal.tech_focus:
        items.append(_milestone("tech_focus_present", ">=", 1, turn + 10, turn, "maintain a concrete tech focus"))
    if domain == "diplomacy" or goal.primary_rival_player_id is not None:
        items.append(_milestone("rival_review_present", ">=", 1, turn + 10, turn, "name or review a primary rival"))
    return items[:4]


def _milestone(metric: str, comparison: str, target: int, due_turn: int,
               created_turn: int, description: str) -> Dict[str, Any]:
    return {
        "id": f"{metric}:{created_turn}:{due_turn}",
        "metric": metric,
        "comparison": comparison,
        "target": target,
        "due_turn": due_turn,
        "created_turn": created_turn,
        "last_checked_turn": created_turn,
        "last_value": None,
        "status": "planned",
        "description": description,
    }


def _metric_value(metric: str, counts: Mapping[str, int], goal: GoalVector) -> int:
    if metric == "city_count":
        return int(counts.get("city", 0))
    if metric == "unit_count":
        return int(counts.get("unit", 0))
    if metric == "tech_focus_present":
        return 1 if goal.tech_focus else 0
    if metric == "rival_review_present":
        return 1 if goal.primary_rival_player_id is not None or goal.stance else 0
    return 0


def _milestone_met(row: Mapping[str, Any], value: int) -> bool:
    target = int(row.get("target", 0) or 0)
    return value >= target if row.get("comparison", ">=") == ">=" else value <= target
