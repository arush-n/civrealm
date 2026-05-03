"""Directed handoff contracts between CivTeam agents.

Information flow answers "who can see what?" Handoffs answer a different
question: "who has transferred responsibility to whom, with which payload and
preconditions?" This module keeps those transfers typed, auditable, and small.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


WILDCARD = "*"
ADVISORS = (
    "threat_map",
    "settlement_planner",
    "mechanics_tutor",
    "public_mood",
    "ambition_broker",
    "succession_council",
    "strategy_tutor",
    "cartographer_logistics",
    "city_health_monitor",
    "territory_manager",
    "intelligence_director",
    "verification_auditor",
    "mcts_rollout_planner",
    "war_games_council",
    "historian_archivist",
    "training_director",
    "defense_planner",
    "diplomacy_review",
    "research_planner",
    "economy_planner",
    "city_plan",
    "interaction_budget",
)
ACTING_ROLES = ("diplomat", "military", "engineer", "governor", "science", "economy", "utility")
EXECUTOR_ROLES = ("military", "engineer", "governor", "economy")


@dataclass(frozen=True)
class HandoffContract:
    kind: str
    senders: Tuple[str, ...]
    recipients: Tuple[str, ...]
    required_payload: Tuple[str, ...]
    description: str = ""

    def allows(self, sender: str, recipient: str) -> bool:
        return _allowed(sender, self.senders) and _allowed(recipient, self.recipients)


@dataclass(frozen=True)
class HandoffPacket:
    sender: str
    recipient: str
    kind: str
    turn: int
    payload: Dict[str, Any]
    reason: str = ""
    provenance: Tuple[str, ...] = ()
    accepted: bool = True

    def packet_id(self) -> str:
        body = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha1(body.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["provenance"] = list(self.provenance)
        data["packet_id"] = self.packet_id()
        return data


@dataclass(frozen=True)
class HandoffValidation:
    ok: bool
    reason: str = ""


HANDOFF_CONTRACTS: Dict[str, HandoffContract] = {
    "observation": HandoffContract(
        "observation",
        ("env",),
        ("coordinator",),
        ("turn", "available_actions"),
        "The env transfers the current decision surface to the coordinator.",
    ),
    "goal": HandoffContract(
        "goal",
        ("strategist",),
        ("coordinator",) + ACTING_ROLES + EXECUTOR_ROLES,
        ("goal",),
        "The strategist transfers the current civilization command.",
    ),
    "advisor_report": HandoffContract(
        "advisor_report",
        ADVISORS,
        (WILDCARD,),
        ("purpose", "report"),
        "A non-acting specialist transfers compressed state to its caller/readers.",
    ),
    "proposal": HandoffContract(
        "proposal",
        ACTING_ROLES,
        ("arbiter",),
        ("action", "score", "source"),
        "An acting role transfers an env-facing proposal to arbitration.",
    ),
    "action": HandoffContract(
        "action",
        ("arbiter",),
        ("env",),
        ("action_tuple", "legal_actions"),
        "The arbiter transfers one selected legal action to the env boundary.",
    ),
    "macro_directive": HandoffContract(
        "macro_directive",
        ("council",),
        ACTING_ROLES + EXECUTOR_ROLES,
        ("agenda_domain", "proposal_id", "doctrine"),
        "The council transfers a macro decision to live role executors.",
    ),
    "government_call": HandoffContract(
        "government_call",
        ("government_leader", "president", "dictator", "leader"),
        ADVISORS + ACTING_ROLES + EXECUTOR_ROLES,
        ("department", "subdepartment", "reason"),
        "The leader/cabinet layer calls a subdepartment for this decision surface.",
    ),
    "latent_request": HandoffContract(
        "latent_request",
        ADVISORS,
        (
            "government_leader",
            "foreign_affairs_department",
            "interior_department",
            "operations_department",
            "treasury_department",
            "science_department",
            "defense_department",
        ),
        ("request_type", "severity", "subject"),
        "A subagent escalates a non-action concern to its parent government layer.",
    ),
}


class HandoffLedger:
    """Append-only directed responsibility-transfer log."""

    def __init__(self, contracts: Optional[Mapping[str, HandoffContract]] = None):
        self.contracts = dict(contracts or HANDOFF_CONTRACTS)
        self.packets: List[HandoffPacket] = []
        self.rejections: List[Dict[str, Any]] = []

    def record(self, packet: HandoffPacket) -> HandoffValidation:
        check = self.validate(packet)
        if not check.ok:
            self.rejections.append({"packet": packet.to_dict(), "reason": check.reason})
            return check
        self.packets.append(packet)
        return HandoffValidation(True)

    def validate(self, packet: HandoffPacket) -> HandoffValidation:
        contract = self.contracts.get(packet.kind)
        if contract is None:
            return HandoffValidation(False, f"unknown handoff kind {packet.kind!r}")
        if not contract.allows(packet.sender, packet.recipient):
            return HandoffValidation(
                False,
                f"{packet.sender!r}->{packet.recipient!r} not allowed for {packet.kind!r}",
            )
        missing = [key for key in contract.required_payload if key not in packet.payload]
        if missing:
            return HandoffValidation(False, f"missing payload keys: {missing}")
        return HandoffValidation(True)

    def read_for(self, recipient: str, *, kind: Optional[str] = None, limit: int = 32) -> List[HandoffPacket]:
        rows = [
            packet for packet in self.packets
            if packet.recipient in {recipient, WILDCARD}
            and (kind is None or packet.kind == kind)
        ]
        return rows[-limit:]

    def snapshot(self, limit: int = 64) -> Dict[str, Any]:
        return {
            "packets": [packet.to_dict() for packet in self.packets[-limit:]],
            "counts": handoff_counts(self.packets),
            "rejections": list(self.rejections[-limit:]),
        }


def make_handoff(sender: str,
                 recipient: str,
                 kind: str,
                 turn: int,
                 payload: Mapping[str, Any],
                 *,
                 reason: str = "",
                 provenance: Sequence[str] = (),
                 accepted: bool = True) -> HandoffPacket:
    return HandoffPacket(
        sender=str(sender),
        recipient=str(recipient),
        kind=str(kind),
        turn=int(turn),
        payload=dict(payload),
        reason=str(reason),
        provenance=tuple(str(p) for p in provenance),
        accepted=bool(accepted),
    )


def summarize_handoffs(records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    ledger = HandoffLedger()
    for record in records:
        for packet in handoffs_from_trace_record(record):
            ledger.record(packet)
    counts = handoff_counts(ledger.packets)
    has_goal = counts["kinds"].get("goal", 0) > 0
    has_proposal = counts["kinds"].get("proposal", 0) > 0
    has_action = counts["kinds"].get("action", 0) > 0
    return {
        "ok": not ledger.rejections and has_goal and has_proposal and has_action,
        "counts": counts,
        "rejections": list(ledger.rejections),
        "has_goal_handoff": has_goal,
        "has_proposal_handoff": has_proposal,
        "has_action_handoff": has_action,
        "packets": len(ledger.packets),
    }


def handoffs_from_trace_record(record: Mapping[str, Any]) -> List[HandoffPacket]:
    if record.get("type") != "action":
        return []
    turn = int(record.get("turn", 0) or 0)
    role = str(record.get("role") or "unknown")
    action = dict(record.get("action") or {})
    packets = [
        make_handoff("strategist", role, "goal", turn, {"goal": dict(record.get("goal") or {})},
                     provenance=(f"trace:{record.get('step_index', 0)}",)),
        make_handoff(role, "arbiter", "proposal", turn, {
            "action": action,
            "score": record.get("score"),
            "source": record.get("source"),
        }, reason=str(record.get("reason") or ""),
                     provenance=(f"trace:{record.get('step_index', 0)}",)),
        make_handoff("arbiter", "env", "action", turn, {
            "action_tuple": list(record.get("action_tuple") or []),
            "legal_actions": list(record.get("legal_actions") or []),
        }, reason="selected env action",
                     provenance=(f"trace:{record.get('step_index', 0)}",)),
    ]
    for name, report in (record.get("subagent_reports") or {}).items():
        payload = dict(report if isinstance(report, dict) else {"report": report})
        payload.setdefault("purpose", payload.get("purpose", "trace advisor report"))
        payload.setdefault("report", payload.get("report", {}))
        packets.append(make_handoff(str(name), role, "advisor_report", turn, payload))
    return packets


def handoff_counts(packets: Sequence[HandoffPacket]) -> Dict[str, Dict[str, int]]:
    return {
        "kinds": _counts(p.kind for p in packets),
        "senders": _counts(p.sender for p in packets),
        "recipients": _counts(p.recipient for p in packets),
        "edges": _counts(f"{p.sender}->{p.recipient}" for p in packets),
    }


def _allowed(value: str, allowed: Tuple[str, ...]) -> bool:
    return WILDCARD in allowed or str(value) in set(allowed)


def _counts(values: Iterable[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for value in values:
        out[str(value)] = out.get(str(value), 0) + 1
    return out
