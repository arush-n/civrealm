"""Route live strategist goals through the macro council.

This is the runtime bridge between the ecosystem contract and the existing
`GoalVector` path. The council may alter macro doctrine and emit role handoffs,
but it never emits Freeciv env tuples.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Tuple

from civrealm.civ_team.architecture.ecosystem import (
    CouncilDecision,
    CouncilProposal,
    run_council_vote,
)
from civrealm.civ_team.blackboard import GoalVector


DOCTRINE_TARGETS: Dict[str, Tuple[float, float, float, float]] = {
    "expansion": (0.55, 0.15, 0.18, 0.12),
    "domestic": (0.34, 0.16, 0.22, 0.28),
    "military": (0.12, 0.58, 0.18, 0.12),
    "diplomacy": (0.18, 0.12, 0.22, 0.48),
    "science": (0.18, 0.12, 0.55, 0.15),
    "economy": (0.25, 0.12, 0.25, 0.38),
}


def route_goal_through_council(goal: Any,
                               blackboard: Any,
                               *,
                               source: str = "strategist") -> tuple[Any, CouncilDecision]:
    """Run a macro council vote and return a routed goal vector."""
    normalized = goal.normalized()
    agenda = agenda_from_goal(normalized)
    decision = run_council_vote(
        blackboard.ecosystem,
        agenda,
        proposals_for_goal(normalized, agenda),
    )
    routed = apply_council_decision(normalized, decision)
    blackboard.record_council_decision(decision, routed.as_dict(), source=source)
    for handoff in live_role_handoffs(decision):
        blackboard.record_handoff(
            "council",
            handoff["recipient"],
            "macro_directive",
            handoff,
            reason=f"council selected {decision.winner.proposal_id}",
            provenance=["council.decision", f"agenda:{agenda}"],
        )
    return routed, decision


def agenda_from_goal(goal: Any) -> str:
    weights = {
        "expansion": float(goal.expansion_weight),
        "war": float(goal.military_weight),
        "science": float(goal.tech_weight),
        "diplomacy": float(goal.diplomacy_weight),
    }
    winner = max(weights, key=weights.get)
    if winner == "diplomacy" and goal.primary_rival_player_id is None:
        return "diplomacy"
    return winner


def proposals_for_goal(goal: Any, agenda: str) -> Tuple[CouncilProposal, ...]:
    """Create macro-only proposals for the selected agenda."""
    if agenda == "expansion":
        return (
            CouncilProposal(
                "frontier_push",
                "frontier_commissioner",
                "expansion",
                "expansion",
                "Expand through settlement while the identity stays evidence-grounded.",
                executor_roles=("engineer", "governor"),
                risk=0.22,
                identity_alignment=0.95,
            ),
            CouncilProposal(
                "domestic_consolidation",
                "domestic_prefect",
                "expansion",
                "domestic",
                "Slow expansion enough to keep cities and budgets coherent.",
                executor_roles=("governor", "economy"),
                risk=0.12,
                identity_alignment=0.88,
            ),
        )
    if agenda == "war":
        commitment = _war_commitment(goal)
        return (
            CouncilProposal(
                "border_pressure",
                "war_minister",
                "war",
                "military",
                "Apply controlled pressure without bypassing tensor executors.",
                executor_roles=("military", "economy", "diplomat"),
                risk=_risk_from_goal(goal, 0.35 - 0.20 * commitment),
                identity_alignment=min(0.98, 0.82 + 0.16 * commitment),
            ),
            CouncilProposal(
                "armed_deterrence",
                "foreign_minister",
                "war",
                "diplomacy",
                "Avoid premature attacks and use deterrence while relations are unclear.",
                executor_roles=("diplomat", "military"),
                risk=min(0.35, 0.16 + 0.10 * commitment),
                identity_alignment=max(0.72, 0.86 - 0.12 * commitment),
            ),
        )
    if agenda == "science":
        return (
            CouncilProposal(
                "research_compounding",
                "science_minister",
                "science",
                "science",
                "Push research focus while keeping production support available.",
                executor_roles=("science", "governor"),
                risk=0.12,
                identity_alignment=0.9,
            ),
            CouncilProposal(
                "market_labs",
                "treasury_minister",
                "science",
                "economy",
                "Fund research through stable budget and markets.",
                executor_roles=("economy", "science"),
                risk=0.08,
                identity_alignment=0.86,
            ),
        )
    return (
        CouncilProposal(
            "trade_stability",
            "foreign_minister",
            "diplomacy",
            "diplomacy",
            "Improve relations while preserving strategic autonomy.",
            executor_roles=("diplomat", "economy"),
            risk=0.08,
            identity_alignment=0.9,
        ),
        CouncilProposal(
            "watchful_neutrality",
            "war_minister",
            "diplomacy",
            "military",
            "Keep deterrence visible while the diplomat seeks deals.",
            executor_roles=("military", "diplomat"),
            risk=0.2,
            identity_alignment=0.82,
        ),
    )


def apply_council_decision(goal: Any,
                           decision: CouncilDecision,
                           *,
                           blend: float = 0.35) -> Any:
    target = DOCTRINE_TARGETS.get(decision.winner.doctrine, DOCTRINE_TARGETS["domestic"])
    keep = max(0.0, min(1.0, 1.0 - blend))
    take = max(0.0, min(1.0, blend))
    routed = goal.__class__(
        expansion_weight=goal.expansion_weight * keep + target[0] * take,
        military_weight=goal.military_weight * keep + target[1] * take,
        tech_weight=goal.tech_weight * keep + target[2] * take,
        diplomacy_weight=goal.diplomacy_weight * keep + target[3] * take,
        primary_rival_player_id=goal.primary_rival_player_id,
        tech_focus=list(goal.tech_focus),
        build_focus=list(goal.build_focus),
        stance=dict(goal.stance),
        notes=_append_council_note(goal.notes, decision),
    )
    return routed.normalized()


def live_role_handoffs(decision: CouncilDecision) -> Tuple[Dict[str, Any], ...]:
    return tuple(
        {
            "recipient": _live_role_name(str(row.get("recipient", ""))),
            "kind": "macro_directive",
            "agenda_domain": decision.agenda_domain,
            "proposal_id": decision.winner.proposal_id,
            "doctrine": decision.winner.doctrine,
            "summary": decision.winner.summary,
            "order_text": _role_order_text(
                _live_role_name(str(row.get("recipient", ""))),
                decision,
            ),
        }
        for row in decision.executor_handoffs
        if _live_role_name(str(row.get("recipient", "")))
    )


def _risk_from_goal(goal: GoalVector, base: float) -> float:
    if goal.primary_rival_player_id is not None:
        return max(0.15, base - 0.08)
    return base


def _war_commitment(goal: Any) -> float:
    military = float(getattr(goal, "military_weight", 0.0))
    diplomacy = float(getattr(goal, "diplomacy_weight", 0.0))
    build_focus = " ".join(str(item).lower() for item in getattr(goal, "build_focus", []) or [])
    equipment_signal = 0.10 if any(
        token in build_focus
        for token in ("warrior", "barracks", "walls", "phalanx", "city walls")
    ) else 0.0
    return max(0.0, min(1.0, military - diplomacy + equipment_signal))


def _append_council_note(notes: str, decision: CouncilDecision) -> str:
    prefix = str(notes or "").strip()
    roles = ",".join(
        _live_role_name(str(row.get("recipient", "")))
        for row in decision.executor_handoffs
        if _live_role_name(str(row.get("recipient", "")))
    )
    order = (
        f"executive_order:{decision.winner.summary} "
        f"roles={roles} doctrine={decision.winner.doctrine}"
    )
    council = (
        f"council:{decision.agenda_domain}/{decision.winner.proposal_id} "
        f"->{decision.winner.doctrine}"
    )
    if prefix:
        return f"{order}; source_note={prefix[:120]}; {council}"
    return f"{order}; {council}"


def _role_order_text(recipient: str, decision: CouncilDecision) -> str:
    return (
        f"{recipient} should interpret the {decision.winner.doctrine} doctrine "
        f"through legal actions only: {decision.winner.summary}"
    )


def _live_role_name(name: str) -> str:
    return {
        "military_executor": "military",
        "engineer_executor": "engineer",
        "governor_executor": "governor",
        "economy_executor": "economy",
    }.get(name, name)
