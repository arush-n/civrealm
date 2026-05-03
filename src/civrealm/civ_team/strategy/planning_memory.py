"""Long-horizon planning memory for LLM strategy control.

The strategist needs more than the current observation: it needs durable
commitments, stale-plan decay, and explicit checkpoint feedback. This module
keeps that state small and auditable so LLM calls see the strategic delta
without being flooded by raw Freeciv tensors.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.runtime.domain_model.state_summary import count_entities
from civrealm.civ_team.strategy.planning_ledger import (
    dominant_domain,
    revoke_commitment,
    update_plan_ledger,
)


COUNT_FIELDS = ("city", "unit", "others_unit", "others_city", "others_player")


def refresh_long_horizon_state(ctx: Any,
                               goal: GoalVector,
                               council_decision: Any = None
                               ) -> Dict[str, Any]:
    """Update delta summary, doctrine journal, and plan ledger."""
    bb = ctx.blackboard
    turn = int((ctx.info or {}).get("turn", bb.turn) or 0)
    counts = _counts(ctx.info or {}, ctx.observation)
    world_delta = build_world_delta(bb.world_delta, counts, turn)
    bb.set_shared_state("world_delta", world_delta, "strategist")
    journal = update_doctrine_journal(bb.doctrine_journal, goal, counts, turn)
    bb.set_shared_state("doctrine_journal", journal, "strategist")
    ledger, signals = update_plan_ledger(bb.plan_ledger, goal, counts, turn)
    bb.set_shared_state("plan_ledger", ledger, "strategist")
    _record_metrics_and_memory(bb, world_delta, journal, ledger, signals, council_decision)
    return {
        "world_delta": world_delta,
        "doctrine_journal": journal,
        "plan_ledger": ledger,
        "signals": signals,
    }


def build_world_delta(previous: Mapping[str, Any] | None,
                      counts: Mapping[str, int],
                      turn: int) -> Dict[str, Any]:
    previous_counts = dict((previous or {}).get("counts") or {})
    changes = {
        field: int(counts.get(field, 0)) - int(previous_counts.get(field, 0))
        for field in COUNT_FIELDS
        if previous_counts
        and int(counts.get(field, 0)) != int(previous_counts.get(field, 0))
    }
    if not previous_counts:
        summary = "Initial strategic frame captured."
    elif not changes:
        summary = "No material count changes since the last strategist refresh."
    else:
        parts = [f"{field} {delta:+d}" for field, delta in sorted(changes.items())]
        summary = "Since last strategist refresh: " + ", ".join(parts) + "."
    return {
        "kind": "civteam.world_delta.v1",
        "turn": turn,
        "phase": _phase(turn),
        "counts": dict(counts),
        "previous_counts": previous_counts,
        "changes": changes,
        "summary": summary,
        "high_stakes": bool(
            changes.get("city", 0) < 0
            or changes.get("others_unit", 0) > 0
            or changes.get("others_city", 0) > 0
        ),
    }


def update_doctrine_journal(previous: Mapping[str, Any] | None,
                            goal: GoalVector,
                            counts: Mapping[str, int],
                            turn: int,
                            ttl_turns: int = 40,
                            max_entries: int = 12) -> Dict[str, Any]:
    entries = [
        dict(row) for row in (previous or {}).get("entries", [])
        if isinstance(row, Mapping)
    ]
    active: List[Dict[str, Any]] = []
    retired_count = int((previous or {}).get("retired_count", 0) or 0)
    for row in entries:
        age = max(0, turn - int(row.get("turn", turn) or turn))
        if row.get("status") == "revoked" or age > ttl_turns:
            retired_count += 1
            continue
        row["age_turns"] = age
        row["decay"] = round(max(0.0, 1.0 - age / max(float(ttl_turns), 1.0)), 3)
        active.append(row)
    domain, weight = dominant_domain(goal)
    commitments = _commitments(goal, counts, turn)
    active.append({
        "entry_id": f"doctrine:{turn}:{len(active) + 1}",
        "turn": turn,
        "expires_turn": turn + ttl_turns,
        "status": "active",
        "domain": domain,
        "weight": round(weight, 3),
        "phase": _phase(turn),
        "summary": (
            f"Prioritize {domain} in {_phase(turn)} phase; "
            f"cities={counts.get('city', 0)}, units={counts.get('unit', 0)}."
        ),
        "commitments": commitments,
        "age_turns": 0,
        "decay": 1.0,
    })
    return {
        "kind": "civteam.doctrine_journal.v1",
        "last_updated_turn": turn,
        "ttl_turns": ttl_turns,
        "retired_count": retired_count,
        "entries": active[-max_entries:],
    }


def _counts(info: Dict[str, Any], observation: Any) -> Dict[str, int]:
    return {field: count_entities(info, observation, field) for field in COUNT_FIELDS}


def _commitments(goal: GoalVector, counts: Mapping[str, int], turn: int) -> List[str]:
    commitments = []
    if goal.expansion_weight >= 0.35:
        commitments.append(f"Expansion checkpoint: reach at least {max(3, counts.get('city', 0) + 1)} cities by turn {turn + 20}.")
    if goal.military_weight >= 0.35:
        commitments.append(f"Defense checkpoint: field enough units for {counts.get('city', 0)} cities by turn {turn + 15}.")
    if goal.tech_weight >= 0.35 and goal.tech_focus:
        commitments.append(f"Research checkpoint: keep focus on {', '.join(goal.tech_focus[:3])} through turn {turn + 10}.")
    if goal.diplomacy_weight >= 0.35 or goal.primary_rival_player_id is not None:
        commitments.append(f"Diplomacy checkpoint: review rival posture by turn {turn + 10}.")
    return commitments


def _phase(turn: int) -> str:
    if turn < 50:
        return "early"
    if turn < 150:
        return "mid"
    return "late"


def _record_metrics_and_memory(bb: Any,
                               world_delta: Mapping[str, Any],
                               journal: Mapping[str, Any],
                               ledger: Mapping[str, Any],
                               signals: List[Dict[str, Any]],
                               council_decision: Any) -> None:
    bb.bump("strategic_memory.refresh")
    if world_delta.get("changes"):
        bb.bump("strategic_memory.world_delta.changed")
    for signal in signals:
        bb.bump(f"strategic_memory.milestone.{signal.get('status')}")
    winner = getattr(council_decision, "winner", None)
    bb.write_memory(
        namespace="strategic_memory",
        key=f"turn:{bb.turn}",
        value={
            "world_delta": world_delta.get("summary"),
            "doctrine_entries": len(journal.get("entries", [])),
            "ledger_signals": signals,
            "council_winner": getattr(winner, "proposal_id", ""),
        },
        writer="strategist",
        tags=["strategy", "doctrine", "plan_ledger"],
        allow_cross_writer=True,
    )
