"""Typed information flow for shared agent state.

The blackboard holds CivTeam's shared state; this module makes the communication
contract explicit. Agents publish typed signals, readers consume channels they
are allowed to see, and trace validators can prove env-to-agent and
agent-to-agent handoffs occurred.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


WILDCARD = "*"
CHANNEL_SPECS: Dict[str, Dict[str, Any]] = {
    "env.state": {
        "writers": ("env",),
        "readers": WILDCARD,
        "ttl": 1,
        "description": "Raw or summarized environment facts for the current turn.",
    },
    "env.legal_actions": {
        "writers": ("env",),
        "readers": WILDCARD,
        "ttl": 1,
        "description": "Legal action affordances surfaced by Freeciv or extracted envs.",
    },
    "env.explanation": {
        "writers": ("environment_explainer",),
        "readers": WILDCARD,
        "ttl": 4,
        "description": "Compact explanation of phase, pressures, risks, and role focus.",
    },
    "brain.goal": {
        "writers": ("strategist",),
        "readers": WILDCARD,
        "ttl": 8,
        "description": "Civilization-level goal vector and posture.",
    },
    "brain.opening": {
        "writers": ("strategist",),
        "readers": WILDCARD,
        "ttl": 8,
        "description": "Named early-game opening selected by the strategist.",
    },
    "brain.directive": {
        "writers": ("strategist",),
        "readers": WILDCARD,
        "ttl": 8,
        "description": "Emergent strategy directive selected from context and outcome memory.",
    },
    "brain.decision_context": {
        "writers": ("decision_context",),
        "readers": WILDCARD,
        "ttl": 4,
        "description": "Grounded reasoning frame connecting memory, advisors, and tensor routing.",
    },
    "government.plan": {
        "writers": ("government_leader",),
        "readers": WILDCARD,
        "ttl": 2,
        "description": "Leader-selected cabinet/subdepartment tree for this decision surface.",
    },
    "government.context": {
        "writers": ("government_leader",),
        "readers": WILDCARD,
        "ttl": 2,
        "description": "Recipient-scoped context slice for one government subtree.",
    },
    "government.delegation": {
        "writers": ("strategist", "diplomat", "science"),
        "readers": WILDCARD,
        "ttl": 2,
        "description": "Agent-local decision to call subagents or process context directly.",
    },
    "agent.private_state": {
        "writers": (
            "government_leader",
            "strategist",
            "diplomat",
            "science",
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
            "military",
            "engineer",
            "governor",
            "economy",
            "utility",
        ),
        "readers": WILDCARD,
        "ttl": 4,
        "description": "Private per-agent state snapshot derived from scoped context/report/action.",
    },
    "council.decision": {
        "writers": ("council", "strategist"),
        "readers": WILDCARD,
        "ttl": 8,
        "description": "Macro-level council decision before role/tensor execution.",
    },
    "advisor.report": {
        "writers": (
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
        ),
        "readers": WILDCARD,
        "ttl": 4,
        "description": "Non-acting specialist summaries for other agents.",
    },
    "government.latent_request": {
        "writers": (
            "mechanics_tutor",
            "diplomacy_review",
            "defense_planner",
            "settlement_planner",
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
            ),
        "readers": WILDCARD,
        "ttl": 8,
        "description": "Upward request from a subagent to a parent department or leader.",
    },
    "government.review": {
        "writers": ("review_board", "diplomacy_review"),
        "readers": WILDCARD,
        "ttl": 4,
        "description": "Government-authority review disposition for a proposed action.",
    },
    "role.proposal": {
        "writers": ("diplomat", "military", "engineer", "governor", "science", "economy", "utility"),
        "readers": ("arbiter", "auditor", "trainer", "strategist"),
        "ttl": 1,
        "description": "Env-facing action proposals before arbitration.",
    },
    "tensor.context": {
        "writers": ("military", "engineer", "governor", "economy"),
        "readers": ("tensor_policy", "trainer", "auditor", "arbiter"),
        "ttl": 1,
        "description": "Goal-conditioned tensor policy context and selected action.",
    },
    "memory.event": {
        "writers": WILDCARD,
        "readers": WILDCARD,
        "ttl": 64,
        "description": "Durable shared memory entry with provenance.",
    },
    "safety.grounding": {
        "writers": ("diplomat", "science", "arbiter", "utility"),
        "readers": ("arbiter", "auditor", "strategist"),
        "ttl": 4,
        "description": "Legality, grounding, or fallback justification.",
    },
}


@dataclass(frozen=True)
class InformationSignal:
    """One typed message flowing through the shared-state blackboard."""

    channel: str
    sender: str
    turn: int
    payload: Dict[str, Any]
    recipient: Optional[str] = None
    confidence: float = 1.0
    ttl_turns: Optional[int] = None
    provenance: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()

    def is_alive(self, current_turn: int) -> bool:
        ttl = self.ttl_turns
        if ttl is None:
            ttl = int(CHANNEL_SPECS.get(self.channel, {}).get("ttl", 1))
        return int(current_turn) - int(self.turn) <= ttl

    def digest(self) -> str:
        encoded = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha1(encoded.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["provenance"] = list(self.provenance)
        data["tags"] = list(self.tags)
        data["digest"] = self.digest()
        return data


@dataclass(frozen=True)
class FlowValidation:
    ok: bool
    reason: str = ""


class InformationFlowBus:
    """In-memory bus that enforces channel read/write contracts."""

    def __init__(self, channel_specs: Optional[Mapping[str, Mapping[str, Any]]] = None):
        self.channel_specs = {
            name: dict(spec)
            for name, spec in (channel_specs or CHANNEL_SPECS).items()
        }
        self.signals: List[InformationSignal] = []
        self.rejections: List[Dict[str, Any]] = []

    def publish(self, signal: InformationSignal) -> FlowValidation:
        check = self.validate_write(signal)
        if not check.ok:
            self.rejections.append({"signal": signal.to_dict(), "reason": check.reason})
            return check
        self.signals.append(signal)
        return FlowValidation(True)

    def read(self,
             reader: str,
             *,
             turn: Optional[int] = None,
             channels: Optional[Iterable[str]] = None,
             min_confidence: float = 0.0) -> List[InformationSignal]:
        wanted = set(channels or self.channel_specs.keys())
        now = max((s.turn for s in self.signals), default=0) if turn is None else int(turn)
        out: List[InformationSignal] = []
        for signal in self.signals:
            if signal.channel not in wanted:
                continue
            if not self.can_read(reader, signal.channel):
                continue
            if signal.recipient not in (None, reader, WILDCARD):
                continue
            if signal.confidence < min_confidence:
                continue
            if not signal.is_alive(now):
                continue
            out.append(signal)
        return out

    def validate_write(self, signal: InformationSignal) -> FlowValidation:
        if signal.channel not in self.channel_specs:
            return FlowValidation(False, f"unknown channel {signal.channel!r}")
        if not self.can_write(signal.sender, signal.channel):
            return FlowValidation(
                False,
                f"{signal.sender!r} cannot write {signal.channel!r}",
            )
        if not isinstance(signal.payload, dict):
            return FlowValidation(False, "payload must be a dict")
        if signal.confidence < 0.0 or signal.confidence > 1.0:
            return FlowValidation(False, "confidence must be in [0, 1]")
        return FlowValidation(True)

    def can_write(self, role: str, channel: str) -> bool:
        return _role_allowed(role, self.channel_specs[channel]["writers"])

    def can_read(self, role: str, channel: str) -> bool:
        return _role_allowed(role, self.channel_specs[channel]["readers"])

    def snapshot(self, *, turn: Optional[int] = None, limit: int = 64) -> Dict[str, Any]:
        now = max((s.turn for s in self.signals), default=0) if turn is None else int(turn)
        live = [s for s in self.signals if s.is_alive(now)]
        return {
            "signals": [s.to_dict() for s in live[-limit:]],
            "counts": flow_counts(live),
            "rejections": list(self.rejections[-limit:]),
        }


def publish_blackboard_state(bus: InformationFlowBus,
                             blackboard: Any,
                             observation: Any,
                             info: Mapping[str, Any]) -> None:
    """Publish current env/blackboard facts into the typed bus."""

    turn = int((info or {}).get("turn", getattr(blackboard, "turn", 0)) or 0)
    available = dict((info or {}).get("available_actions") or {})
    bus.publish(InformationSignal(
        "env.state",
        "env",
        turn,
        {
            "turn": turn,
            "my_player_id": (info or {}).get("my_player_id", getattr(blackboard, "civ_id", None)),
            "obs_keys": sorted(observation.keys()) if isinstance(observation, dict) else [],
        },
        tags=("env", "observation"),
    ))
    bus.publish(InformationSignal(
        "env.legal_actions",
        "env",
        turn,
        {"ctrl_types": sorted(available), "actor_counts": _actor_counts(available)},
        tags=("env", "affordance"),
    ))
    if getattr(blackboard, "goals", None) is not None:
        bus.publish(InformationSignal(
            "brain.goal",
            "strategist",
            turn,
            dict(blackboard.goals.as_dict()),
            provenance=("blackboard.goals",),
            tags=("goal", "llm_to_tensor"),
        ))
    opening = getattr(blackboard, "opening_plan", None)
    if opening:
        bus.publish(InformationSignal(
            "brain.opening",
            "strategist",
            turn,
            dict(opening),
            provenance=("blackboard.opening_plan",),
            tags=("opening", "llm_to_tensor"),
        ))
    directive = getattr(blackboard, "strategy_directive", None)
    if directive:
        bus.publish(InformationSignal(
            "brain.directive",
            "strategist",
            turn,
            dict(directive),
            provenance=("blackboard.strategy_directive",),
            tags=("strategy", "llm_to_tensor"),
        ))
    frame = getattr(blackboard, "environment_frame", None)
    if frame:
        bus.publish(InformationSignal(
            "env.explanation",
            "environment_explainer",
            turn,
            dict(frame),
            provenance=("blackboard.environment_frame",),
            tags=("environment", "explanation"),
        ))
    government_plan = getattr(blackboard, "government_plan", None)
    if government_plan:
        bus.publish(InformationSignal(
            "government.plan",
            "government_leader",
            turn,
            dict(government_plan),
            provenance=("blackboard.government_plan",),
            tags=("government", "cabinet"),
        ))
    for recipient, context in (getattr(blackboard, "government_contexts", {}) or {}).items():
        bus.publish(InformationSignal(
            "government.context",
            "government_leader",
            turn,
            dict(context if isinstance(context, Mapping) else {"context": context}),
            recipient=str(recipient),
            provenance=("blackboard.government_contexts",),
            tags=("government", "context", str(recipient)),
        ))
    for sender, delegation in (getattr(blackboard, "government_delegations", {}) or {}).items():
        bus.publish(InformationSignal(
            "government.delegation",
            str(sender),
            turn,
            dict(delegation if isinstance(delegation, Mapping) else {"delegation": delegation}),
            provenance=("blackboard.government_delegations",),
            tags=("government", "delegation", str(sender)),
        ))
    agent_states = getattr(blackboard, "agent_states", None)
    if agent_states is not None:
        for state in agent_states.snapshot(limit=256).get("states", []):
            sender = str(state.get("name") or "government_leader")
            bus.publish(InformationSignal(
                "agent.private_state",
                sender if sender != "utility" else "government_leader",
                turn,
                dict(state),
                recipient=sender,
                provenance=("blackboard.agent_states",),
                tags=("agent_state", sender),
            ))
    for name, record in (getattr(blackboard, "subagent_reports", {}) or {}).items():
        bus.publish(InformationSignal(
            "advisor.report",
            str(name),
            int(record.get("turn", turn) if isinstance(record, dict) else turn),
            dict(record if isinstance(record, dict) else {"report": record}),
            provenance=(f"subagent_reports.{name}",),
            tags=("advisor", str(name)),
        ))


def signals_from_trace_record(record: Mapping[str, Any]) -> List[InformationSignal]:
    """Reconstruct information-flow signals from one interaction trace record."""

    if record.get("type") != "action":
        return []
    turn = int(record.get("turn", 0) or 0)
    role = str(record.get("role") or "unknown")
    source = str(record.get("source") or "unknown")
    action = dict(record.get("action") or {})
    signals = [
        InformationSignal(
            "env.legal_actions",
            "env",
            turn,
            {
                "role": role,
                "ctrl_type": action.get("ctrl_type"),
                "actor_id": action.get("actor_id"),
                "legal_actions": list(record.get("legal_actions") or []),
            },
            recipient=role,
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "env"),
        ),
        InformationSignal(
            "brain.goal",
            "strategist",
            turn,
            dict(record.get("goal") or {}),
            recipient=role,
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "goal"),
        ),
        InformationSignal(
            "role.proposal",
            role,
            turn,
            {
                "source": source,
                "score": record.get("score"),
                "urgency": record.get("urgency"),
                "proposal_count": record.get("proposal_count"),
                "action": action,
            },
            recipient="arbiter",
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "proposal", source),
        ),
    ]
    if source == "tensor_policy" or role in {"military", "engineer", "governor", "economy"}:
        signals.append(InformationSignal(
            "tensor.context",
            role,
            turn,
            {
                "goal": dict(record.get("goal") or {}),
                "opening_plan": dict(record.get("opening_plan") or {}),
                "strategy_directive": dict(record.get("strategy_directive") or {}),
                "environment_frame": dict(record.get("environment_frame") or {}),
                "fronts": dict(record.get("fronts") or {}),
                "city_plans": dict(record.get("city_plans") or {}),
                "action": action,
                "source": source,
            },
            recipient="tensor_policy",
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "tensor", source),
        ))
    if record.get("opening_plan"):
        signals.append(InformationSignal(
            "brain.opening",
            "strategist",
            turn,
            dict(record.get("opening_plan") or {}),
            recipient=role,
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "opening"),
        ))
    if record.get("strategy_directive"):
        signals.append(InformationSignal(
            "brain.directive",
            "strategist",
            turn,
            dict(record.get("strategy_directive") or {}),
            recipient=role,
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "strategy"),
        ))
    if record.get("environment_frame"):
        signals.append(InformationSignal(
            "env.explanation",
            "environment_explainer",
            turn,
            dict(record.get("environment_frame") or {}),
            recipient=role,
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "environment"),
        ))
    if record.get("government_plan"):
        signals.append(InformationSignal(
            "government.plan",
            "government_leader",
            turn,
            dict(record.get("government_plan") or {}),
            recipient=role,
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "government"),
        ))
    if record.get("government_context"):
        signals.append(InformationSignal(
            "government.context",
            "government_leader",
            turn,
            dict(record.get("government_context") or {}),
            recipient=role,
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "government", "context"),
        ))
    if record.get("government_delegation"):
        signals.append(InformationSignal(
            "government.delegation",
            role,
            turn,
            dict(record.get("government_delegation") or {}),
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "government", "delegation"),
        ))
    if record.get("agent_state"):
        signals.append(InformationSignal(
            "agent.private_state",
            role,
            turn,
            dict(record.get("agent_state") or {}),
            recipient=role,
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "agent_state", role),
        ))
    for name, report in (record.get("subagent_reports") or {}).items():
        signals.append(InformationSignal(
            "advisor.report",
            str(name),
            turn,
            dict(report if isinstance(report, dict) else {"report": report}),
            recipient=role,
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "advisor", str(name)),
        ))
    if record.get("ownership") or record.get("fusion"):
        signals.append(InformationSignal(
            "safety.grounding",
            "arbiter",
            turn,
            {
                "ownership": dict(record.get("ownership") or {}),
                "fusion": dict(record.get("fusion") or {}),
            },
            provenance=(f"trace:{record.get('step_index', 0)}",),
            tags=("trace", "grounding"),
        ))
    return signals


def summarize_information_flow(records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Summarize a trace as explicit shared-state communication."""

    bus = InformationFlowBus()
    for record in records:
        for signal in signals_from_trace_record(record):
            bus.publish(signal)
    counts = flow_counts(bus.signals)
    has_env_to_agent = counts["channels"].get("env.legal_actions", 0) > 0
    has_agent_to_agent = (
        counts["channels"].get("brain.goal", 0)
        + counts["channels"].get("brain.opening", 0)
        + counts["channels"].get("brain.directive", 0)
        + counts["channels"].get("government.plan", 0)
        + counts["channels"].get("government.context", 0)
        + counts["channels"].get("government.delegation", 0)
        + counts["channels"].get("advisor.report", 0)
        + counts["channels"].get("role.proposal", 0)
    ) > 0
    has_brain_to_tensor = any(
        signal.channel == "tensor.context"
        and "goal" in signal.payload
        for signal in bus.signals
    )
    return {
        "ok": not bus.rejections and has_env_to_agent and has_agent_to_agent,
        "counts": counts,
        "rejections": list(bus.rejections),
        "has_env_to_agent": has_env_to_agent,
        "has_agent_to_agent": has_agent_to_agent,
        "has_brain_to_tensor": has_brain_to_tensor,
        "signals": len(bus.signals),
    }


def flow_counts(signals: Sequence[InformationSignal]) -> Dict[str, Dict[str, int]]:
    return {
        "channels": _counts(s.channel for s in signals),
        "senders": _counts(s.sender for s in signals),
        "recipients": _counts(s.recipient or WILDCARD for s in signals),
        "tags": _counts(tag for s in signals for tag in s.tags),
    }


def _role_allowed(role: str, allowed: Any) -> bool:
    if allowed == WILDCARD:
        return True
    return str(role) in set(str(x) for x in allowed)


def _counts(values: Iterable[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for value in values:
        out[str(value)] = out.get(str(value), 0) + 1
    return out


def _actor_counts(available: Mapping[str, Any]) -> Dict[str, int]:
    return {
        str(ctrl): len(actors or {})
        for ctrl, actors in available.items()
    }
