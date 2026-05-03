"""Deterministic semantic topic tokens for LLM context windows."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping

from pydantic import BaseModel, ConfigDict, Field


class ContextTopic(BaseModel):
    """One bounded context chunk with an explicit semantic role."""

    model_config = ConfigDict(extra="forbid")

    topic_id: str
    title: str
    priority: int = 1
    source: str = "runtime"
    bullets: List[str] = Field(default_factory=list)


def topics_from_agent_payload(agent_name: str,
                              payload: Mapping[str, Any]) -> List[ContextTopic]:
    """Convert legacy mixed dictionaries into role-readable topic chunks."""
    gov = _mapping(payload.get("government_context"))
    persona = _mapping(payload.get("office_persona"))
    state = _mapping(payload.get("agent_state"))
    manual = _mapping(gov.get("manual_briefing"))
    political = _mapping(gov.get("political_structure"))
    delegation = _mapping(payload.get("delegation"))
    return _nonempty([
        _topic("decision_brief", "Current decision question", 4, "runtime", [
            f"question={_decision_question(agent_name)}",
            f"authority={_decision_authority(agent_name)}",
            f"binding_constraints={_binding_constraints(agent_name)}",
            f"legal_ctrl_types={_path(gov, 'legal_action_summary', 'ctrl_types')}",
        ]),
        _topic("role_identity", "Role identity and persona", 3, "persona", [
            f"agent={agent_name}",
            f"office={persona.get('office')}",
            f"risk_bias={persona.get('risk_bias')}",
            f"jurisdiction={manual.get('specialty')}",
        ]),
        _topic("working_memory", "Agent working memory", 2, "agent_state", [
            f"departments={state.get('departments')}",
            f"phase_state_keys={state.get('phase_state_keys')}",
            f"memory_refs={state.get('memory_refs')}",
        ]),
        _topic("government_scope", "Scoped government brief", 3, "government_context", [
            f"recipient={gov.get('recipient')}",
            f"departments={gov.get('departments')}",
            f"purpose={gov.get('purpose')}",
            f"goal_slice={_compact(gov.get('goal_slice'), 180)}",
        ]),
        _topic("political_structure", "Government operating structure", 4, "government", [
            f"name={political.get('name')}",
            f"thesis={political.get('thesis')}",
            f"decision_rule={political.get('decision_rule')}",
            f"risk={_compact(political.get('risks'), 160)}",
        ]),
        _topic("legal_affordances", "Legal action surface", 4, "government_context", [
            f"ctrl_types={_path(gov, 'legal_action_summary', 'ctrl_types')}",
            f"actor_counts={_path(gov, 'legal_action_summary', 'actor_counts')}",
            f"sampled_actors={_compact(_path(gov, 'legal_action_summary', 'actors'), 180)}",
        ]),
        _topic("manual_grounding", "Freeciv mechanics grounding", 3, "freeciv_manual", [
            f"specialty={manual.get('specialty')}",
            *[str(rule) for rule in (manual.get("operating_rules") or [])[:3]],
        ]),
        _topic("delegation", "Delegation decision", 2, "government_delegation", [
            f"mode={delegation.get('mode')}",
            f"selected_subagents={delegation.get('selected_subagents')}",
            f"reason={delegation.get('reason')}",
        ]),
    ])


def topics_from_swarm_context(context: Mapping[str, Any]) -> List[ContextTopic]:
    """Extract high-level parseable topics from a Swarm context bundle."""
    tools = _mapping(context.get("tools"))
    manual = _mapping(context.get("manual_context"))
    parent = _mapping(manual.get("parent"))
    subagents = _mapping(manual.get("subagents"))
    gov = _mapping(context.get("government_plan"))
    scoped = _mapping(context.get("government_context"))
    political = _mapping(gov.get("political_structure"))
    return _nonempty([
        _topic("decision_brief", "Current decision question", 4, "runtime", [
            f"question={_decision_question(str(context.get('agent', 'agent')))}",
            f"authority={_decision_authority(str(context.get('agent', 'agent')))}",
            f"binding_constraints={_binding_constraints(str(context.get('agent', 'agent')))}",
        ]),
        _topic("swarm_identity", "LLM agent task frame", 3, "swarm", [
            f"agent={context.get('agent')}",
            f"instructions={context.get('instructions')}",
            f"handoffs={context.get('handoffs')}",
        ]),
        _topic("empire_government", "Leader agenda and doctrine", 3, "government", [
            f"agenda={gov.get('agenda')}",
            f"doctrine={gov.get('doctrine')}",
            f"reasoning={gov.get('reasoning')}",
        ]),
        _topic("political_structure", "Government operating structure", 4, "government", [
            f"name={political.get('name')}",
            f"thesis={political.get('thesis')}",
            f"decision_rule={political.get('decision_rule')}",
            f"research_basis={_compact(political.get('research_basis'), 180)}",
        ]),
        _topic("subagent_map", "One-layer child agents", 4, "freeciv_manual", [
            f"available={context.get('available_subagents')}",
            f"called={context.get('subagents')}",
            f"child_specialties={_child_specialties(subagents)}",
        ]),
        _topic("manual_grounding", "Freeciv mechanics grounding", 3, "freeciv_manual", [
            f"parent_specialty={parent.get('specialty')}",
            *[str(rule) for rule in (parent.get("operating_rules") or [])[:3]],
        ]),
        _topic("scoped_state", "Scoped state and legal surface", 3, "government_context", [
            f"recipient={scoped.get('recipient')}",
            f"phase={_path(scoped, 'environment', 'phase')}",
            f"legal_ctrl_types={_path(scoped, 'legal_action_summary', 'ctrl_types')}",
            f"pressures={_compact(scoped.get('pressures'), 160)}",
        ]),
        _topic("tool_outputs", "Read-only tool outputs", 1, "tools", [
            f"tool_names={sorted(tools)}",
            f"denied_tools={context.get('denied_tools')}",
        ]),
    ])


def render_topic_tokens(topics: Iterable[ContextTopic],
                        *,
                        max_chars: int = 1400) -> str:
    """Render topic chunks in a stable XML-like shape for small LLMs."""
    ordered = sorted(topics, key=lambda t: (-t.priority, t.topic_id))
    parts = ["<civ_context version=\"topic_tokens.v1\">"]
    for topic in ordered:
        parts.append(
            f"<topic id=\"{topic.topic_id}\" priority=\"{topic.priority}\" "
            f"source=\"{topic.source}\">"
        )
        parts.append(f"title: {topic.title}")
        for bullet in topic.bullets[:6]:
            if bullet and "None" not in bullet:
                parts.append(f"- {bullet}")
        parts.append("</topic>")
    parts.append("</civ_context>")
    text = "\n".join(parts)
    return text if len(text) <= max_chars else text[:max_chars] + "\n...<topic tokens truncated>"


def _topic(topic_id: str, title: str, priority: int, source: str,
           bullets: List[str]) -> ContextTopic:
    return ContextTopic(topic_id=topic_id, title=title, priority=priority,
                        source=source, bullets=[b for b in bullets if b])


def _nonempty(topics: List[ContextTopic]) -> List[ContextTopic]:
    return [topic for topic in topics if topic.bullets]


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _path(value: Mapping[str, Any], *keys: str) -> Any:
    current: Any = value
    for key in keys:
        current = current.get(key) if isinstance(current, Mapping) else None
    return current


def _child_specialties(subagents: Mapping[str, Any]) -> Dict[str, Any]:
    return {name: _mapping(card).get("specialty") for name, card in subagents.items()}


def _compact(value: Any, max_chars: int) -> str:
    text = str(value if value is not None else {})
    return text if len(text) <= max_chars else text[:max_chars] + "..."


def _decision_question(agent_name: str) -> str:
    return {
        "strategist": "Which civilization priorities should guide all executors next?",
        "diplomat": "Which exact legal diplomacy/player action best serves the current stance?",
        "science": "Which exact legal technology action best unlocks the current bottleneck?",
    }.get(agent_name, "Which bounded recommendation should this role provide?")


def _decision_authority(agent_name: str) -> str:
    return {
        "strategist": "may set GoalVector and stances; must not emit env actions",
        "diplomat": "may propose one legal dipl/player action only",
        "science": "may propose one legal tech action only",
    }.get(agent_name, "may report scoped advice only")


def _binding_constraints(agent_name: str) -> str:
    base = "legal masks, ownership contracts, source governance, blackboard facts"
    return base + (", gameplay grounding" if agent_name == "strategist" else ", exact legal action strings")
