"""Government-mediated review and upward latent requests.

This module keeps "safety" and "hinting" out of direct action code. Small
subagents submit review requests upward; the active political structure decides
whether a request is a warning, an escalation, or a veto.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, Iterable, List, Mapping

from pydantic import BaseModel, ConfigDict, Field

from civrealm.civ_team.architecture.information_flow import InformationSignal


class LatentRequest(BaseModel):
    """A subagent request that can climb toward the government leader."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = ""
    turn: int = 0
    sender: str
    parent: str = "government_leader"
    request_type: str
    severity: float = 0.0
    confidence: float = 1.0
    subject: Dict[str, Any] = Field(default_factory=dict)
    suggested_departments: List[str] = Field(default_factory=list)
    suggested_subdepartments: List[str] = Field(default_factory=list)
    reason: str = ""
    evidence: Dict[str, Any] = Field(default_factory=dict)
    status: str = "open"


class AuthorityPolicy(BaseModel):
    """How a political structure treats review pressure."""

    model_config = ConfigDict(extra="forbid")

    structure_name: str
    authority_model: str
    warning_threshold: float
    escalation_threshold: float
    veto_threshold: float
    description: str


class ReviewDecision(BaseModel):
    """Final disposition after government authority is applied."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    turn: int
    structure_name: str
    authority_model: str
    disposition: str
    confidence: float
    reviewers: List[str] = Field(default_factory=list)
    reason: str = ""
    request: Dict[str, Any] = Field(default_factory=dict)


AUTHORITY_POLICIES: Dict[str, AuthorityPolicy] = {
    "frontier_cabinet": AuthorityPolicy(
        structure_name="frontier_cabinet",
        authority_model="executive_override_with_constitutional_floor",
        warning_threshold=0.35,
        escalation_threshold=0.65,
        veto_threshold=0.85,
        description="Frontier leadership tolerates risk unless reviewers show severe harm.",
    ),
    "security_council": AuthorityPolicy(
        structure_name="security_council",
        authority_model="defense_veto",
        warning_threshold=0.20,
        escalation_threshold=0.35,
        veto_threshold=0.50,
        description="Defense reviewers can veto risky actions during crisis routing.",
    ),
    "foreign_ministry": AuthorityPolicy(
        structure_name="foreign_ministry",
        authority_model="diplomatic_review_board",
        warning_threshold=0.25,
        escalation_threshold=0.45,
        veto_threshold=0.65,
        description="Diplomatic reviewers can veto concessions with poor relation evidence.",
    ),
    "technocratic_cabinet": AuthorityPolicy(
        structure_name="technocratic_cabinet",
        authority_model="expert_warning",
        warning_threshold=0.30,
        escalation_threshold=0.60,
        veto_threshold=0.80,
        description="Expert advisors warn first; veto requires high-confidence risk.",
    ),
    "cabinet_directive": AuthorityPolicy(
        structure_name="cabinet_directive",
        authority_model="majority_advice",
        warning_threshold=0.30,
        escalation_threshold=0.55,
        veto_threshold=0.75,
        description="Default cabinet combines warnings unless severity is high.",
    ),
}


def make_latent_request(blackboard: Any, **kwargs: Any) -> Dict[str, Any]:
    """Validate and stamp a latent request for the current turn."""

    turn = int(kwargs.pop("turn", getattr(blackboard, "turn", 0)) or 0)
    req = LatentRequest(turn=turn, **kwargs)
    data = req.model_dump(mode="json")
    if not data["request_id"]:
        data["request_id"] = _request_id(data)
    return data


def submit_latent_request(blackboard: Any,
                          request: Mapping[str, Any],
                          *,
                          max_items: int = 128) -> Dict[str, Any]:
    """Publish an upward request without taking an env action."""

    data = dict(request)
    if not data.get("request_id"):
        data["request_id"] = _request_id(data)
    if not hasattr(blackboard, "latent_requests"):
        return data
    blackboard.latent_requests.append(data)
    if len(blackboard.latent_requests) > max_items:
        blackboard.latent_requests = blackboard.latent_requests[-max_items:]
    blackboard.bump(f"latent_request.{data.get('request_type', 'unknown')}")
    blackboard.bump(f"latent_request.sender.{data.get('sender', 'unknown')}")
    blackboard.record_coordination(
        "latent_request",
        {
            "sender": data.get("sender"),
            "parent": data.get("parent"),
            "request_type": data.get("request_type"),
            "severity": data.get("severity"),
        },
    )
    blackboard.record_handoff(
        str(data.get("sender", "subagent")),
        str(data.get("parent", "government_leader")),
        "latent_request",
        data,
        reason=str(data.get("reason", "")),
        provenance=["government.review"],
    )
    blackboard.write_memory(
        namespace=f"latent_request.{data.get('sender', 'unknown')}",
        key=str(data["request_id"]),
        value=data,
        writer=str(data.get("sender", "subagent")),
        tags=["latent_request", str(data.get("request_type", "unknown"))],
    )
    blackboard.publish_signal(InformationSignal(
        "government.latent_request",
        str(data.get("sender", "subagent")),
        int(data.get("turn", getattr(blackboard, "turn", 0)) or 0),
        data,
        recipient=str(data.get("parent", "government_leader")),
        provenance=("government.review",),
        tags=("government", "latent_request", str(data.get("request_type", "unknown"))),
    ))
    return data


def open_latent_requests(blackboard: Any,
                         *,
                         max_age: int = 8,
                         limit: int = 12) -> List[Dict[str, Any]]:
    """Return recent unresolved requests for government planning."""

    turn = int(getattr(blackboard, "turn", 0) or 0)
    rows: List[Dict[str, Any]] = []
    for request in reversed(getattr(blackboard, "latent_requests", []) or []):
        if request.get("status", "open") != "open":
            continue
        try:
            age = turn - int(request.get("turn", turn) or turn)
        except (TypeError, ValueError):
            age = 0
        if age > max_age:
            continue
        rows.append(dict(request))
        if len(rows) >= limit:
            break
    return list(reversed(rows))


def authority_policy_for(blackboard: Any) -> AuthorityPolicy:
    plan = getattr(blackboard, "government_plan", {}) or {}
    structure = (plan.get("political_structure") or {}).get("name") or plan.get("regime_style")
    return AUTHORITY_POLICIES.get(str(structure), AUTHORITY_POLICIES["cabinet_directive"])


def adjudicate_review(blackboard: Any,
                      request: Mapping[str, Any],
                      *,
                      base_assessment: str,
                      reviewers: Iterable[str],
                      reason: str = "") -> Dict[str, Any]:
    """Resolve a subagent review under the current political structure."""

    policy = authority_policy_for(blackboard)
    severity = _clip(float(request.get("severity", 0.0) or 0.0))
    confidence = _clip(float(request.get("confidence", 1.0) or 1.0))
    pressure = severity * confidence
    if base_assessment == "veto" and pressure >= policy.veto_threshold:
        disposition = "veto"
    elif pressure >= policy.escalation_threshold:
        disposition = "escalate"
    elif pressure >= policy.warning_threshold or base_assessment == "warn":
        disposition = "warn"
    else:
        disposition = "allow"
    decision = ReviewDecision(
        request_id=str(request.get("request_id", "")),
        turn=int(request.get("turn", getattr(blackboard, "turn", 0)) or 0),
        structure_name=policy.structure_name,
        authority_model=policy.authority_model,
        disposition=disposition,
        confidence=round(confidence, 4),
        reviewers=[str(name) for name in reviewers],
        reason=reason or str(request.get("reason", "")),
        request=dict(request),
    ).model_dump(mode="json")
    record_review_decision(blackboard, decision)
    return decision


def record_review_decision(blackboard: Any,
                           decision: Mapping[str, Any],
                           *,
                           max_items: int = 128) -> Dict[str, Any]:
    data = dict(decision)
    if not hasattr(blackboard, "review_decisions"):
        return data
    blackboard.review_decisions.append(data)
    if len(blackboard.review_decisions) > max_items:
        blackboard.review_decisions = blackboard.review_decisions[-max_items:]
    blackboard.bump(f"review.decision.{data.get('disposition', 'unknown')}")
    blackboard.bump(f"review.structure.{data.get('structure_name', 'unknown')}")
    blackboard.record_coordination(
        "review_decision",
        {
            "request_id": data.get("request_id"),
            "disposition": data.get("disposition"),
            "structure": data.get("structure_name"),
        },
    )
    blackboard.publish_signal(InformationSignal(
        "government.review",
        "review_board",
        int(data.get("turn", getattr(blackboard, "turn", 0)) or 0),
        data,
        recipient="arbiter",
        provenance=("government.review",),
        tags=("government", "review", str(data.get("disposition", "unknown"))),
    ))
    return data


def request_pressure(requests: Iterable[Mapping[str, Any]],
                     target: str) -> float:
    """Aggregate request pressure for a department or subdepartment."""

    total = 0.0
    for request in requests:
        names = set(request.get("suggested_departments") or [])
        names.update(request.get("suggested_subdepartments") or [])
        if target not in names:
            continue
        total += _clip(float(request.get("severity", 0.0) or 0.0)) * _clip(
            float(request.get("confidence", 1.0) or 1.0)
        )
    return min(1.0, total)


def _request_id(data: Mapping[str, Any]) -> str:
    raw = "|".join(
        str(data.get(key, ""))
        for key in ("turn", "sender", "request_type", "subject", "reason")
    )
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
