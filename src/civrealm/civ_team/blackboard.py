"""Shared team state. Strategist writes goals, tactical roles read them."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from civrealm.civ_team.foreign_relations import foreign_relations_as_dict
from civrealm.civ_team.architecture.information_flow import (
    InformationFlowBus,
    InformationSignal,
    signals_from_trace_record,
)
from civrealm.civ_team.architecture.handoff import HandoffLedger, make_handoff
from civrealm.civ_team.architecture.ecosystem import (
    EcosystemState,
    advance_society_for_turn,
    default_ecosystem,
)
from civrealm.civ_team.architecture.agent_state import AgentStateStore
from civrealm.civ_team.architecture.persona import persona_for_agent
from civrealm.civ_team.memory import AgentMemoryStore, MemoryQuery, MemoryWriteResult

TURN_STICKY_CTRL_TYPES = {"city", "gov", "tech", "player", "dipl"}
UNIT_STICKY_ACTION_PREFIXES = (
    "build road",
    "build railroad",
    "irrigation",
    "mine",
    "transform",
    "cultivate",
    "plant",
    "fortify",
    "sentry",
    "auto explore",
    "explore",
    "pillage",
    "fortress",
    "airbase",
    "pollution",
)

SHARED_STATE_OWNERS = {
    "goals": "strategist",
    "opening_plan": "strategist",
    "strategy_directive": "strategist",
    "environment_frame": "environment_explainer",
    "foreign_relations": "env",
    "fronts": "threat_map",
    "city_plans": "city_plan",
    "strategic_flags": "interaction_budget",
    "action_economy_plan": "interaction_budget",
    "logistics_plan": "cartographer_logistics",
    "city_health_plan": "city_health_monitor",
    "territory_plan": "territory_manager",
    "opponent_beliefs": "intelligence_director",
    "verification_audit": "verification_auditor",
    "rollout_plan": "mcts_rollout_planner",
    "wargame_forecasts": "war_games_council",
    "historical_doctrine": "historian_archivist",
    "world_delta": "strategist",
    "doctrine_journal": "strategist",
    "plan_ledger": "strategist",
    "training_priorities": "training_director",
    "government_plan": "government_leader",
    "government_contexts": "government_leader",
    "tensor_task_board": "task_board",
}


@dataclass
class GoalVector:
    expansion_weight: float = 0.25
    military_weight: float = 0.25
    tech_weight: float = 0.25
    diplomacy_weight: float = 0.25
    primary_rival_player_id: Optional[int] = None
    tech_focus: List[str] = field(default_factory=list)
    build_focus: List[str] = field(default_factory=list)
    stance: Dict[int, str] = field(default_factory=dict)
    notes: str = ""

    def normalized(self) -> "GoalVector":
        total = (self.expansion_weight + self.military_weight
                 + self.tech_weight + self.diplomacy_weight)
        if total <= 1e-9:
            total = 1.0
            weights = (0.25, 0.25, 0.25, 0.25)
        else:
            weights = (
                self.expansion_weight / total,
                self.military_weight / total,
                self.tech_weight / total,
                self.diplomacy_weight / total,
            )
        return GoalVector(
            expansion_weight=weights[0],
            military_weight=weights[1],
            tech_weight=weights[2],
            diplomacy_weight=weights[3],
            primary_rival_player_id=self.primary_rival_player_id,
            tech_focus=list(self.tech_focus),
            build_focus=list(self.build_focus),
            stance=dict(self.stance),
            notes=self.notes,
        )

    def as_dict(self) -> Dict:
        return {
            "expansion": self.expansion_weight,
            "military": self.military_weight,
            "tech": self.tech_weight,
            "diplomacy": self.diplomacy_weight,
            "primary_rival": self.primary_rival_player_id,
            "tech_focus": self.tech_focus,
            "build_focus": self.build_focus,
            "stance": self.stance,
            "notes": self.notes,
        }


@dataclass
class TeamBlackboard:
    civ_id: Optional[int] = None
    turn: int = -1
    goals: GoalVector = field(default_factory=GoalVector)
    last_strategist_turn: int = -10_000
    recent_events: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    completed_actors_this_turn: set = field(default_factory=set)
    interaction_trace: List[Dict[str, Any]] = field(default_factory=list)
    opening_plan: Dict[str, Any] = field(default_factory=dict)
    strategy_directive: Dict[str, Any] = field(default_factory=dict)
    environment_frame: Dict[str, Any] = field(default_factory=dict)
    foreign_relations: Dict[int, Any] = field(default_factory=dict)
    fronts: Dict[str, Any] = field(default_factory=dict)
    city_plans: Dict[Any, Dict[str, Any]] = field(default_factory=dict)
    strategic_flags: Dict[str, Any] = field(default_factory=dict)
    action_economy_plan: Dict[str, Any] = field(default_factory=dict)
    logistics_plan: Dict[str, Any] = field(default_factory=dict)
    city_health_plan: Dict[str, Any] = field(default_factory=dict)
    territory_plan: Dict[str, Any] = field(default_factory=dict)
    opponent_beliefs: Dict[str, Any] = field(default_factory=dict)
    verification_audit: Dict[str, Any] = field(default_factory=dict)
    rollout_plan: Dict[str, Any] = field(default_factory=dict)
    wargame_forecasts: Dict[str, Any] = field(default_factory=dict)
    historical_doctrine: Dict[str, Any] = field(default_factory=dict)
    world_delta: Dict[str, Any] = field(default_factory=dict)
    doctrine_journal: Dict[str, Any] = field(default_factory=dict)
    plan_ledger: Dict[str, Any] = field(default_factory=dict)
    training_priorities: Dict[str, Any] = field(default_factory=dict)
    government_plan: Dict[str, Any] = field(default_factory=dict)
    government_contexts: Dict[str, Any] = field(default_factory=dict)
    tensor_task_board: Dict[str, Any] = field(default_factory=dict)
    government_delegations: Dict[str, Any] = field(default_factory=dict)
    latent_requests: List[Dict[str, Any]] = field(default_factory=list)
    review_decisions: List[Dict[str, Any]] = field(default_factory=list)
    subagent_reports: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    ecosystem: EcosystemState = field(default_factory=default_ecosystem)
    council_trace: List[Dict[str, Any]] = field(default_factory=list)
    handoff_trace: List[Dict[str, Any]] = field(default_factory=list)
    coordination_trace: List[Dict[str, Any]] = field(default_factory=list)
    llm_outputs: List[Dict[str, Any]] = field(default_factory=list)
    memory: AgentMemoryStore = field(default_factory=AgentMemoryStore)
    agent_states: AgentStateStore = field(default_factory=AgentStateStore)
    information_bus: InformationFlowBus = field(default_factory=InformationFlowBus)
    handoff_ledger: HandoffLedger = field(default_factory=HandoffLedger)
    advisor_input_digests: Dict[str, str] = field(default_factory=dict)
    learned_messages: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    stage2_settler_timing: Dict[str, Any] = field(default_factory=dict)

    def begin_turn(self, turn: int) -> None:
        try:
            turn_value = int(turn)
        except (TypeError, ValueError):
            turn_value = self.turn
        if turn_value != self.turn:
            previous_holders = {
                name: holder.name
                for name, holder in getattr(self.ecosystem, "holders", {}).items()
            }
            self.turn = turn_value
            self.completed_actors_this_turn.clear()
            self.advisor_input_digests.clear()
            self.ecosystem = advance_society_for_turn(self.ecosystem, turn_value)
            changed = {
                name: holder
                for name, holder in getattr(self.ecosystem, "holders", {}).items()
                if previous_holders.get(name) and previous_holders.get(name) != holder.name
            }
            for office, holder in changed.items():
                self.bump(f"society.succession.{office}")
                self.log_event(
                    f"T{self.turn} succession: {office} passed from "
                    f"{holder.predecessor} to {holder.name}"
                )
                self.record_coordination(
                    "society_succession",
                    {
                        "office": office,
                        "predecessor": holder.predecessor,
                        "successor": holder.name,
                        "faction": holder.faction,
                        "temperament": holder.temperament,
                        "ambition": holder.ambition,
                    },
                )

    def log_event(self, text: str, max_items: int = 64) -> None:
        self.recent_events.append(text)
        if len(self.recent_events) > max_items:
            self.recent_events = self.recent_events[-max_items:]

    def bump(self, key: str, delta: float = 1.0) -> None:
        self.metrics[key] = self.metrics.get(key, 0.0) + delta

    def record_coordination(self, kind: str, data: Dict[str, Any],
                            max_items: int = 128) -> Dict[str, Any]:
        record = {
            "turn": self.turn,
            "kind": kind,
            "data": dict(data or {}),
        }
        self.coordination_trace.append(record)
        if len(self.coordination_trace) > max_items:
            self.coordination_trace = self.coordination_trace[-max_items:]
        return record

    def set_shared_state(self, field_name: str, value: Any, writer: str) -> bool:
        """Write a blackboard field only if the writer owns that field."""
        expected = SHARED_STATE_OWNERS.get(field_name)
        if expected is not None and expected != writer:
            self.bump("state_write.rejected")
            self.log_event(
                f"state write rejected: {writer} cannot write {field_name} "
                f"(owner={expected})"
            )
            return False
        setattr(self, field_name, value)
        self.record_coordination(
            "state_write",
            {"field": field_name, "writer": writer},
        )
        return True

    def publish_signal(self, signal: InformationSignal) -> bool:
        result = self.information_bus.publish(signal)
        if result.ok:
            self.bump(f"infoflow.publish.{signal.channel}")
            return True
        self.bump("infoflow.publish.rejected")
        self.log_event(f"infoflow rejected: {result.reason}")
        return False

    def read_signals(self,
                     reader: str,
                     channels: Optional[List[str]] = None,
                     min_confidence: float = 0.0) -> List[InformationSignal]:
        signals = self.information_bus.read(
            reader,
            turn=self.turn,
            channels=channels,
            min_confidence=min_confidence,
        )
        self.bump(f"infoflow.read.{reader}")
        return signals

    def information_flow_snapshot(self, limit: int = 24) -> Dict[str, Any]:
        return self.information_bus.snapshot(turn=self.turn, limit=limit)

    def record_handoff(self,
                       sender: str,
                       recipient: str,
                       kind: str,
                       payload: Dict[str, Any],
                       reason: str = "",
                       provenance: Optional[List[str]] = None) -> bool:
        packet = make_handoff(
            sender,
            recipient,
            kind,
            self.turn,
            payload,
            reason=reason,
            provenance=provenance or [],
        )
        result = self.handoff_ledger.record(packet)
        if result.ok:
            self.bump(f"handoff.{kind}")
            self.record_coordination(
                "handoff",
                {
                    "kind": kind,
                    "sender": sender,
                    "recipient": recipient,
                    "packet_id": packet.packet_id(),
                },
            )
            return True
        self.bump("handoff.rejected")
        self.log_event(f"handoff rejected: {result.reason}")
        return False

    def handoff_snapshot(self, limit: int = 24) -> Dict[str, Any]:
        return self.handoff_ledger.snapshot(limit=limit)

    def write_memory(self,
                     namespace: str,
                     key: str,
                     value: Any,
                     writer: str,
                     confidence: float = 1.0,
                     tags: Optional[List[str]] = None,
                     allow_cross_writer: bool = False) -> MemoryWriteResult:
        result = self.memory.upsert(
            namespace=namespace,
            key=key,
            value=value,
            writer=writer,
            turn=self.turn,
            confidence=confidence,
            tags=tags or [],
            allow_cross_writer=allow_cross_writer,
        )
        if result.ok:
            self.bump(f"memory.write.{namespace}")
        else:
            self.bump("memory.write.rejected")
            self.log_event(f"memory write rejected: {result.reason}")
        return result

    def memory_snapshot(self, limit: int = 24) -> Dict[str, Any]:
        return self.memory.snapshot(limit=limit)

    def publish_learned_message(self,
                                sender: str,
                                vector: List[float],
                                confidence: float = 1.0,
                                max_items: int = 32) -> None:
        self.learned_messages[str(sender)] = {
            "kind": "civteam.learned_message.v1",
            "turn": self.turn,
            "sender": str(sender),
            "confidence": float(confidence),
            "vector": [float(v) for v in list(vector)[:64]],
        }
        if len(self.learned_messages) > max_items:
            ordered = sorted(
                self.learned_messages.items(),
                key=lambda item: int(item[1].get("turn", 0) or 0),
            )
            self.learned_messages = dict(ordered[-max_items:])
        self.bump(f"comm.message.{sender}")
        self.record_coordination(
            "learned_message",
            {"sender": str(sender), "dim": len(self.learned_messages[str(sender)]["vector"])},
        )

    def learned_message_snapshot(self) -> Dict[str, Any]:
        return {
            "kind": "civteam.learned_messages.v1",
            "turn": self.turn,
            "senders": sorted(self.learned_messages),
            "messages": {
                sender: {
                    key: value
                    for key, value in record.items()
                    if key != "vector"
                }
                for sender, record in self.learned_messages.items()
            },
        }

    def record_llm_output(self,
                          agent: str,
                          text: str,
                          payload: Optional[Dict[str, Any]] = None,
                          max_items: int = 256) -> Dict[str, Any]:
        """Record sanitized model output for LLM-only public logs.

        This is intentionally not chain-of-thought. It stores the model's final
        public answer or parsed response text, plus optional model-generated JSON.
        """
        clean_text = " ".join(str(text or "").split())
        if not clean_text:
            clean_text = "(empty LLM output)"
        record = {
            "turn": self.turn,
            "agent": str(agent),
            "text": clean_text[:1000],
        }
        if payload:
            record["payload"] = dict(payload)
        self.llm_outputs.append(record)
        if len(self.llm_outputs) > max_items:
            self.llm_outputs = self.llm_outputs[-max_items:]
        self.bump(f"llm.output.{agent}")
        self.write_memory(
            namespace="llm_outputs",
            key=f"{agent}:turn:{self.turn}:idx:{len(self.llm_outputs)}",
            value=record,
            writer=str(agent),
            tags=["llm_output", str(agent)],
            allow_cross_writer=True,
        )
        return record

    def query_memory_for_agent(self,
                               recipient: str,
                               *,
                               departments: Optional[List[str]] = None,
                               subdepartments: Optional[List[str]] = None,
                               purpose: str = "",
                               tags: Optional[List[str]] = None,
                               limit: int = 6) -> List[Dict[str, Any]]:
        """Return relevance-ranked memory cues for one agent context."""
        cues = self.memory.query_relevant(MemoryQuery(
            recipient=str(recipient),
            departments=tuple(departments or ()),
            subdepartments=tuple(subdepartments or ()),
            purpose=purpose,
            tags=tuple(tags or ()),
            limit=limit,
        ))
        self.bump(f"memory.query.{recipient}")
        self.record_coordination(
            "memory_query",
            {
                "recipient": str(recipient),
                "departments": list(departments or []),
                "subdepartments": list(subdepartments or []),
                "cue_count": len(cues),
            },
        )
        return [cue.as_dict() for cue in cues]

    def agent_state_snapshot(self, limit: int = 24) -> Dict[str, Any]:
        return self.agent_states.snapshot(limit=limit)

    def record_council_decision(self,
                                decision: Any,
                                routed_goal: Dict[str, Any],
                                source: str = "strategist",
                                max_items: int = 64) -> Dict[str, Any]:
        """Record a macro council decision before env-facing role execution."""
        decision_dict = (
            decision.as_dict() if hasattr(decision, "as_dict")
            else dict(decision or {})
        )
        winner = decision_dict.get("winner") or {}
        record = {
            "turn": self.turn,
            "source": source,
            "identity_id": self.ecosystem.identity_id,
            "agenda_domain": decision_dict.get("agenda_domain", ""),
            "winner": winner,
            "votes": list(decision_dict.get("votes") or []),
            "executor_handoffs": list(decision_dict.get("executor_handoffs") or []),
            "rejected_proposals": list(decision_dict.get("rejected_proposals") or []),
            "routed_goal": dict(routed_goal or {}),
        }
        self.council_trace.append(record)
        if len(self.council_trace) > max_items:
            self.council_trace = self.council_trace[-max_items:]
        self.bump(f"council.decision.{record['agenda_domain']}")
        if winner.get("proposal_id"):
            self.bump(f"council.winner.{winner['proposal_id']}")
        self.record_coordination(
            "council_decision",
            {
                "agenda_domain": record["agenda_domain"],
                "winner": winner.get("proposal_id", ""),
                "source": source,
            },
        )
        self.write_memory(
            namespace="council",
            key=f"turn:{self.turn}:decision:{len(self.council_trace)}",
            value=record,
            writer="council",
            tags=["council", record["agenda_domain"], source],
        )
        self.publish_signal(InformationSignal(
            "council.decision",
            "council",
            self.turn,
            record,
            provenance=("blackboard.council_trace",),
            tags=("council", record["agenda_domain"], source),
        ))
        return record

    def record_subagent_report(self,
                               agent_name: str,
                               purpose: str,
                               report: Dict[str, Any],
                               caller: str = "coordinator",
                               inputs: Optional[Dict[str, Any]] = None,
                               max_items: int = 128) -> Dict[str, Any]:
        record = {
            "turn": self.turn,
            "agent": agent_name,
            "caller": caller,
            "purpose": purpose,
            "inputs": dict(inputs or {}),
            "report": dict(report or {}),
        }
        self.subagent_reports[agent_name] = record
        self.agent_states.update_from_report(agent_name, record)
        self.handoff_trace.append(record)
        if len(self.handoff_trace) > max_items:
            self.handoff_trace = self.handoff_trace[-max_items:]
        self.bump(f"subagent.report.{agent_name}")
        self.record_coordination(
            "subagent_report",
            {"agent": agent_name, "caller": caller, "purpose": purpose},
        )
        self.write_memory(
            namespace=f"subagent.{agent_name}",
            key=f"turn:{self.turn}",
            value=record,
            writer=agent_name,
            tags=["subagent", agent_name, caller],
        )
        self.publish_signal(InformationSignal(
            "advisor.report",
            agent_name,
            self.turn,
            record,
            provenance=(f"subagent_reports.{agent_name}",),
            tags=("advisor", agent_name, caller),
        ))
        self.record_handoff(
            agent_name,
            caller,
            "advisor_report",
            {"purpose": purpose, "report": report},
            reason=f"{agent_name} completed advisor report for {caller}",
            provenance=[f"subagent_reports.{agent_name}"],
        )
        return record

    def remember_action(self, ctrl_type: str, actor_id: int,
                        action_name: Optional[str] = None) -> None:
        if _is_turn_sticky_action(ctrl_type, action_name):
            self.completed_actors_this_turn.add((ctrl_type, actor_id))

    def record_interaction(self,
                           role_name: str,
                           ctrl_type: str,
                           actor_id: Any,
                           action_name: str,
                           source: str,
                           score: float,
                           urgency: float,
                           proposal_count: int,
                           reason: str = "",
                           legal_actions: Optional[List[str]] = None,
                           proposal_extra: Optional[Dict[str, Any]] = None
                           ) -> Dict[str, Any]:
        """Record one env-facing decision for smoke validation."""
        proposal_extra = dict(proposal_extra or {})
        tensor_agent = str(proposal_extra.get("tensor_agent") or "")
        self.agent_states.update_from_action(role_name, {
            "turn": self.turn,
            "ctrl_type": ctrl_type,
            "actor_id": actor_id,
            "action_name": action_name,
            "source": source,
        })
        if tensor_agent:
            self.bump(f"tensor_agent_action.{tensor_agent}")
            self.agent_states.update_from_action(tensor_agent, {
                "turn": self.turn,
                "parent_role": role_name,
                "ctrl_type": ctrl_type,
                "actor_id": actor_id,
                "action_name": action_name,
                "source": source,
            })
        record = {
            "type": "action",
            "step_index": len(self.interaction_trace),
            "turn": self.turn,
            "role": role_name,
            "source": source,
            "score": float(score),
            "urgency": float(urgency),
            "proposal_count": int(proposal_count),
            "reason": reason,
            "goal": self.goals.as_dict(),
            "foreign_relations": self.foreign_relations_as_dict(),
            "fronts": dict(self.fronts),
            "opening_plan": dict(self.opening_plan or {}),
            "strategy_directive": dict(self.strategy_directive or {}),
            "environment_frame": dict(self.environment_frame or {}),
            "city_plans": _string_keyed_mapping(self.city_plans),
            "strategic_flags": dict(self.strategic_flags),
            "action_economy_plan": dict(self.action_economy_plan or {}),
            "logistics_plan": dict(self.logistics_plan or {}),
            "city_health_plan": dict(self.city_health_plan or {}),
            "territory_plan": dict(self.territory_plan or {}),
            "opponent_beliefs": dict(self.opponent_beliefs or {}),
            "verification_audit": dict(self.verification_audit or {}),
            "rollout_plan": dict(self.rollout_plan or {}),
            "wargame_forecasts": dict(self.wargame_forecasts or {}),
            "historical_doctrine": dict(self.historical_doctrine or {}),
            "world_delta": dict(self.world_delta or {}),
            "doctrine_journal": dict(self.doctrine_journal or {}),
            "plan_ledger": dict(self.plan_ledger or {}),
            "training_priorities": dict(self.training_priorities or {}),
            "government_plan": dict(self.government_plan or {}),
            "government_context_keys": sorted((self.government_contexts or {}).keys()),
            "government_context": dict((self.government_contexts or {}).get(role_name, {}) or {}),
            "tensor_task_board": dict(self.tensor_task_board or {}),
            "government_delegation": dict((self.government_delegations or {}).get(role_name, {}) or {}),
            "latent_requests": list(self.latent_requests[-8:]),
            "review_decisions": list(self.review_decisions[-8:]),
            "office_persona": persona_for_agent(self, role_name),
            "agent_state": self.agent_states.get(role_name),
            "tensor_agent": tensor_agent or None,
            "tensor_agent_state": self.agent_states.get(tensor_agent) if tensor_agent else {},
            "agent_state_keys": self.agent_states.snapshot(limit=256)["agents"],
            "subagent_reports": _string_keyed_mapping(self.subagent_reports),
            "council": list(self.council_trace[-4:]),
            "handoffs": list(self.handoff_trace[-12:]),
            "memory": self.memory_snapshot(limit=12),
            "learned_messages": self.learned_message_snapshot(),
            "action": {
                "ctrl_type": ctrl_type,
                "actor_id": actor_id,
                "action_name": action_name,
            },
            "action_tuple": [ctrl_type, actor_id, action_name],
            "legal_actions": list(legal_actions or []),
            "candidate_legal_actions": list(
                proposal_extra.get("candidate_legal_actions")
                or legal_actions
                or []
            ),
            "actor_context": _actor_context_from_extra(
                ctrl_type, actor_id, proposal_extra,
            ),
            "city_action_safety": dict(proposal_extra.get("city_action_safety") or {}),
            "growth_block_reason": proposal_extra.get("growth_block_reason"),
            "ownership": proposal_extra.get("ownership", {}),
            "fusion": proposal_extra.get("fusion", {}),
            "fusion_score": proposal_extra.get("fusion_score"),
        }
        self.interaction_trace.append(record)
        self._record_stage2_settler_timing(record)
        self.record_handoff(
            role_name,
            "arbiter",
            "proposal",
            {
                "action": record["action"],
                "score": score,
                "source": source,
            },
            reason=reason,
            provenance=[f"trace:{record['step_index']}"],
        )
        self.record_handoff(
            "arbiter",
            "env",
            "action",
            {
                "action_tuple": record["action_tuple"],
                "legal_actions": record["legal_actions"],
            },
            reason="selected env action",
            provenance=[f"trace:{record['step_index']}"],
        )
        for signal in signals_from_trace_record(record):
            self.publish_signal(signal)
        return record

    def _record_stage2_settler_timing(self, record: Dict[str, Any]) -> None:
        """Track fourth-settler latency without changing action selection."""
        action = record.get("action") if isinstance(record.get("action"), dict) else {}
        actor_context = (
            record.get("actor_context")
            if isinstance(record.get("actor_context"), dict)
            else {}
        )
        ctrl = str(action.get("ctrl_type") or "")
        action_name = _normalize_action_text(action.get("action_name"))
        actor_id = str(action.get("actor_id") or "")
        turn = _safe_int(record.get("turn"), self.turn)
        state = self.stage2_settler_timing
        known = state.setdefault("known_settler_actor_ids", set())
        if not isinstance(known, set):
            known = set(known or [])
            state["known_settler_actor_ids"] = known

        if ctrl == "unit" and _stage2_actor_is_settler(actor_context):
            if not state.get("queue_turn"):
                known.add(actor_id)
            elif not state.get("complete_turn") and actor_id not in known:
                state["complete_turn"] = turn
                state["complete_actor_id"] = actor_id
                queue_turn = _safe_int(state.get("queue_turn"), 0)
                if queue_turn:
                    gap = max(0, turn - queue_turn)
                    self.metrics["stage2.settler.queue_to_complete_turns"] = float(gap)
                    self.bump("stage2.settler.completion_observed")
                    self.record_coordination(
                        "stage2_settler_completion",
                        {
                            "queue_turn": queue_turn,
                            "complete_turn": turn,
                            "queue_to_complete_turns": gap,
                            "actor_id": actor_id,
                        },
                    )

        if state.get("queue_turn"):
            queue_turn = _safe_int(state.get("queue_turn"), 0)
            complete_turn = _safe_int(state.get("complete_turn"), 0)
            age = max(0, turn - queue_turn)
            state["queue_age_turns"] = age
            self.metrics["stage2.settler.queue_age_turns"] = float(age)
            if not complete_turn and age > 12:
                state["slow_queue_pressure"] = True
                self.metrics["stage2.settler.slow_queue_pressure"] = 1.0
                if not state.get("slow_queue_reported"):
                    state["slow_queue_reported"] = True
                    self.record_coordination(
                        "stage2_slow_settler_queue",
                        {
                            "queue_turn": queue_turn,
                            "age_turns": age,
                            "city_id": state.get("queue_city_id", ""),
                        },
                    )

        if ctrl == "unit" and "build city" in action_name:
            city_count = _safe_int(actor_context.get("city_count"), 0)
            if city_count == 2 and not state.get("third_city_turn"):
                state["third_city_turn"] = turn

        if (
            ctrl == "city"
            and "produce settlers" in action_name
            and not state.get("queue_turn")
            and _stage2_is_post_third_queue(record, state)
        ):
            state["queue_turn"] = turn
            state["queue_city_id"] = str(
                actor_context.get("city_id") or action.get("actor_id") or ""
            )
            state["size_at_queue"] = _safe_float(actor_context.get("size"), -1.0)
            self.metrics["stage2.city3.size_at_queue"] = float(
                state["size_at_queue"]
            )
            self.metrics["stage2.settler.queue_turn"] = float(turn)
            self.bump("stage2.settler.queue_observed")
            self.record_coordination(
                "stage2_settler_queue",
                {
                    "queue_turn": turn,
                    "city_id": state["queue_city_id"],
                    "size_at_queue": state["size_at_queue"],
                },
            )

        if (
            ctrl == "unit"
            and "build city" in action_name
            and state.get("queue_turn")
            and not state.get("fourth_city_turn")
            and _safe_int(actor_context.get("city_count"), 0) >= 3
        ):
            state["fourth_city_turn"] = turn
            queue_turn = _safe_int(state.get("queue_turn"), 0)
            complete_turn = _safe_int(state.get("complete_turn"), 0)
            if queue_turn:
                self.metrics["stage2.settler.queue_to_fourth_city_turns"] = float(
                    max(0, turn - queue_turn)
                )
            if complete_turn:
                self.metrics["stage2.settler.complete_to_fourth_city_turns"] = float(
                    max(0, turn - complete_turn)
                )
        if state:
            record["stage2_settler_timing"] = _stage2_timing_snapshot(state)
            record["stage2_metrics"] = {
                key: value
                for key, value in sorted(self.metrics.items())
                if key.startswith("stage2.")
            }

    def record_agent_outcome(self,
                             reward: float,
                             info: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Attach an outcome reflection to the most recent acting agent."""
        if not self.interaction_trace:
            return None
        last = self.interaction_trace[-1]
        role = str(last.get("role") or "unknown")
        action = dict(last.get("action") or {})
        try:
            reward_value = float(reward)
        except (TypeError, ValueError):
            reward_value = 0.0
        turn = int((info or {}).get("turn", self.turn) or self.turn)
        outcome = "improved" if reward_value > 0 else ("regressed" if reward_value < 0 else "unchanged")
        record = {
            "turn": turn,
            "role": role,
            "action": action,
            "reward": reward_value,
            "outcome": outcome,
            "memory_text": (
                f"After {role} selected {action.get('ctrl_type')}:{action.get('actor_id')} "
                f"{action.get('action_name')}, reward was {reward_value:.3f}; "
                f"local outcome was {outcome}."
            ),
            "government_context_digest": (
                (last.get("agent_state") or {}).get("context_digest", "")
            ),
        }
        self.write_memory(
            namespace=f"agent_outcomes.{role}",
            key=f"turn:{turn}:step:{last.get('step_index')}",
            value=record,
            writer=role,
            tags=["agent_outcome", role, outcome],
        )
        self.agent_states.add_memory_ref(
            role,
            f"agent_outcomes.{role}:turn:{turn}:step:{last.get('step_index')}",
        )
        self.bump(f"agent_outcome.{role}.{outcome}")
        return record

    def foreign_relations_as_dict(self) -> Dict[int, Dict[str, Any]]:
        return foreign_relations_as_dict(self.foreign_relations)


def _is_turn_sticky_action(ctrl_type: str, action_name: Optional[str]) -> bool:
    if ctrl_type in TURN_STICKY_CTRL_TYPES:
        return True
    if ctrl_type != "unit" or not action_name:
        return False
    low = action_name.lower().replace("_", " ")
    return any(low.startswith(prefix) for prefix in UNIT_STICKY_ACTION_PREFIXES)


def _stage2_is_post_third_queue(record: Dict[str, Any], state: Dict[str, Any]) -> bool:
    if state.get("third_city_turn"):
        return True
    actor = record.get("actor_context") if isinstance(record.get("actor_context"), dict) else {}
    city_count = _safe_int(actor.get("city_count"), 0)
    target = _safe_int(actor.get("target_city_floor"), 0)
    if city_count >= 3 and (not target or city_count < target):
        return True
    frame = record.get("environment_frame") if isinstance(record.get("environment_frame"), dict) else {}
    facts = frame.get("facts") if isinstance(frame.get("facts"), dict) else {}
    city_count = max(city_count, _safe_int(facts.get("cities"), 0))
    target = target or _safe_int(facts.get("target_city_floor"), 0)
    return city_count >= 3 and (not target or city_count < target)


def _stage2_timing_snapshot(state: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, set):
            out[key] = sorted(value)
        else:
            out[key] = value
    return out


def _stage2_actor_is_settler(actor_context: Dict[str, Any]) -> bool:
    text = _normalize_action_text(
        actor_context.get("unit_name")
        or actor_context.get("unit_type")
        or actor_context.get("name")
    )
    return "settler" in text


def _normalize_action_text(value: Any) -> str:
    return str(value or "").lower().replace("_", " ").replace("-", " ")


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _string_keyed_mapping(value: Dict[Any, Any]) -> Dict[str, Any]:
    return {str(k): v for k, v in (value or {}).items()}


def _actor_context_from_extra(ctrl_type: str,
                              actor_id: Any,
                              proposal_extra: Dict[str, Any]) -> Dict[str, Any]:
    """Persist actor semantics seen by the executor without selecting actions."""
    context = dict(proposal_extra.get("actor_context") or {})
    context.update({
        "actor_kind": ctrl_type,
        "actor_id": actor_id,
    })
    if proposal_extra.get("unit_name"):
        context["unit_name"] = proposal_extra["unit_name"]
    if proposal_extra.get("unit_position"):
        context["unit_position"] = proposal_extra["unit_position"]
    for key in (
        "last_move",
        "city_count",
        "target_city_floor",
        "in_flight_settlers",
        "settler_queue_count",
        "gold_for_buy",
        "at_target_site",
        "target_position",
        "target_source",
        "settlement_route_evaluation",
        "route_alignment_repair",
        "task_alignment_repair",
    ):
        if key in proposal_extra:
            context[key] = proposal_extra[key]
    if proposal_extra.get("city_id") is not None:
        context["city_id"] = proposal_extra["city_id"]
    if proposal_extra.get("city_plan"):
        context["city_plan"] = proposal_extra["city_plan"]
    if proposal_extra.get("tensor_agent"):
        context["tensor_agent"] = proposal_extra["tensor_agent"]
    if proposal_extra.get("tensor_jurisdiction"):
        context["tensor_jurisdiction"] = proposal_extra["tensor_jurisdiction"]
    if proposal_extra.get("tensor_tasks"):
        context["tensor_tasks"] = proposal_extra["tensor_tasks"]
    if proposal_extra.get("raw_legal_count") is not None:
        context["raw_legal_count"] = proposal_extra["raw_legal_count"]
    if proposal_extra.get("candidate_legal_actions"):
        context["candidate_legal_count"] = len(proposal_extra["candidate_legal_actions"])
    if proposal_extra.get("growth_block_reason"):
        context["growth_block_reason"] = proposal_extra["growth_block_reason"]
    return context
