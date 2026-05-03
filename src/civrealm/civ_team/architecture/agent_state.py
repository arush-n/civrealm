"""Per-agent local state contracts.

Shared blackboard fields represent civilization-wide facts. Agent-local state is
different: it records what a specific role/subagent has seen, which scoped
briefing it received, what it delegated, and what it last reported or executed.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping

from pydantic import BaseModel, ConfigDict, Field


AGENT_KIND_BY_NAME = {
    "strategist": "llm_brain",
    "diplomat": "llm_actor",
    "science": "llm_actor",
    "military": "tensor_executor",
    "engineer": "tensor_executor",
    "governor": "tensor_executor",
    "economy": "tensor_executor",
    "settlement_executor": "tensor_executor",
    "worker_infrastructure_executor": "tensor_executor",
    "recon_executor": "tensor_executor",
    "field_defense_executor": "tensor_executor",
    "city_growth_executor": "tensor_executor",
    "city_defense_executor": "tensor_executor",
    "city_economy_executor": "tensor_executor",
    "utility": "fallback",
    "threat_map": "advisor",
    "settlement_planner": "advisor",
    "mechanics_tutor": "advisor",
    "public_mood": "advisor",
    "ambition_broker": "advisor",
    "succession_council": "advisor",
    "strategy_tutor": "advisor",
    "cartographer_logistics": "advisor",
    "city_health_monitor": "advisor",
    "territory_manager": "advisor",
    "intelligence_director": "advisor",
    "verification_auditor": "advisor",
    "mcts_rollout_planner": "advisor",
    "war_games_council": "advisor",
    "historian_archivist": "advisor",
    "training_director": "advisor",
    "diplomacy_review": "advisor",
    "defense_planner": "advisor",
    "research_planner": "advisor",
    "economy_planner": "advisor",
    "city_plan": "advisor",
    "interaction_budget": "advisor",
}


class AgentLocalState(BaseModel):
    """Pydantic snapshot of one agent's private working state."""

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: str = "unknown"
    turn: int = 0
    context_digest: str = ""
    departments: List[str] = Field(default_factory=list)
    phase_state_keys: List[str] = Field(default_factory=list)
    local_focus: Dict[str, Any] = Field(default_factory=dict)
    delegation: Dict[str, Any] = Field(default_factory=dict)
    last_report: Dict[str, Any] = Field(default_factory=dict)
    last_action: Dict[str, Any] = Field(default_factory=dict)
    counters: Dict[str, float] = Field(default_factory=dict)
    memory_refs: List[str] = Field(default_factory=list)


@dataclass
class AgentStateStore:
    """Small state table keyed by agent name."""

    states: Dict[str, AgentLocalState] = field(default_factory=dict)

    def update_from_context(self, name: str, context: Mapping[str, Any]) -> AgentLocalState:
        state = self._state(name)
        data = dict(context or {})
        state.turn = int(data.get("turn", state.turn) or 0)
        state.context_digest = _digest(data)
        state.departments = [str(item) for item in data.get("departments", [])]
        state.phase_state_keys = sorted((data.get("phase_state") or {}).keys())
        state.local_focus = {
            "purpose": data.get("purpose", ""),
            "goal_slice": dict(data.get("goal_slice") or {}),
            "pressures": dict(data.get("pressures") or {}),
            "facts": dict(data.get("relevant_facts") or {}),
            "affordances": dict(data.get("relevant_affordances") or {}),
            "legal_ctrl_types": list((data.get("legal_action_summary") or {}).get("ctrl_types", [])),
        }
        _bump(state, "contexts_seen")
        refs = [
            str(record.get("key"))
            for record in data.get("memory_cues", [])
            if isinstance(record, Mapping) and record.get("key")
        ]
        state.memory_refs = _dedupe(state.memory_refs + refs)[-8:]
        return state

    def update_from_delegation(self, name: str, delegation: Mapping[str, Any]) -> AgentLocalState:
        state = self._state(name)
        state.turn = int(delegation.get("turn", state.turn) or state.turn)
        state.delegation = dict(delegation or {})
        _bump(state, f"delegation.{delegation.get('mode', 'unknown')}")
        return state

    def update_from_report(self, name: str, report: Mapping[str, Any]) -> AgentLocalState:
        state = self._state(name)
        state.turn = int(report.get("turn", state.turn) or state.turn)
        state.last_report = dict(report or {})
        _bump(state, "reports_written")
        return state

    def update_from_action(self, name: str, action: Mapping[str, Any]) -> AgentLocalState:
        state = self._state(name)
        state.turn = int(action.get("turn", state.turn) or state.turn)
        state.last_action = dict(action or {})
        _bump(state, "actions_selected")
        return state

    def add_memory_ref(self, name: str, ref: str) -> AgentLocalState:
        state = self._state(name)
        state.memory_refs = _dedupe(state.memory_refs + [str(ref)])[-8:]
        return state

    def get(self, name: str) -> Dict[str, Any]:
        return self._state(name).model_dump(mode="json")

    def snapshot(self, limit: int = 24) -> Dict[str, Any]:
        rows = sorted(
            self.states.values(),
            key=lambda state: (state.turn, state.name),
            reverse=True,
        )[:max(0, int(limit))]
        return {
            "agents": sorted(self.states),
            "states": [row.model_dump(mode="json") for row in rows],
        }

    def _state(self, name: str) -> AgentLocalState:
        key = str(name)
        if key not in self.states:
            self.states[key] = AgentLocalState(
                name=key,
                kind=AGENT_KIND_BY_NAME.get(key, "unknown"),
            )
        return self.states[key]


def _bump(state: AgentLocalState, key: str, delta: float = 1.0) -> None:
    state.counters[key] = state.counters.get(key, 0.0) + float(delta)


def _digest(value: Mapping[str, Any]) -> str:
    text = json.dumps(dict(value or {}), sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _dedupe(values: List[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out
