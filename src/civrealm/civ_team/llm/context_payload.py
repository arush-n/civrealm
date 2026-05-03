"""Shared prompt payloads for LLM agents."""
from __future__ import annotations

from typing import Any, Dict, Mapping

from civrealm.civ_team.architecture.persona import persona_for_agent
from civrealm.civ_team.government.context_splitter import context_for_recipient
from civrealm.civ_team.llm.context_tokens import (
    render_topic_tokens,
    topics_from_agent_payload,
)


def llm_agent_payload(ctx: Any, agent_name: str) -> Dict[str, Any]:
    """Return bounded state/persona inputs for an LLM role."""

    bb = ctx.blackboard
    return {
        "agent_name": agent_name,
        "agent_state": bb.agent_states.get(agent_name),
        "office_persona": persona_for_agent(bb, agent_name),
        "government_context": context_for_recipient(bb, agent_name),
        "delegation": dict((bb.government_delegations or {}).get(agent_name, {}) or {}),
    }


def render_llm_agent_payload(payload: Mapping[str, Any],
                             max_chars: int = 1300) -> str:
    """Compact deterministic rendering for prompts."""

    topics = render_topic_tokens(
        topics_from_agent_payload(str(payload.get("agent_name", "agent")), payload),
        max_chars=max_chars,
    )
    parts = [
        "Semantic topic tokens:",
        topics,
        "Agent-local state:",
        _compact(payload.get("agent_state"), 260),
        "Office/persona:",
        _compact(payload.get("office_persona"), 240),
        "Scoped government context:",
        _compact(payload.get("government_context"), 260),
        "Delegation decision:",
        _compact(payload.get("delegation"), 160),
    ]
    text = "\n".join(parts)
    cap = max_chars + 520
    return text if len(text) <= cap else text[:cap] + "\n...<agent payload truncated>"


def _compact(value: Any, max_chars: int) -> str:
    text = str(value if value is not None else {})
    return text if len(text) <= max_chars else text[:max_chars] + "...<truncated>"
