"""Repo-native Swarm-style routines, tools, and handoffs for LLM agents.

OpenAI Swarm's useful primitives are simple: agents have instructions, tools,
and handoffs. We keep those semantics locally so the Freeciv loop remains
framework-free, deterministic, and testable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping

from civrealm.civ_team.llm.tools import run_tool
from civrealm.civ_team.government.orchestrator import build_government_plan
from civrealm.civ_team.government.context_splitter import context_for_recipient
from civrealm.civ_team.government.delegation import choose_subagents_for_agent
from civrealm.civ_team.knowledge.freeciv_manual import parent_manual_context
from civrealm.civ_team.llm.context_tokens import (
    render_topic_tokens,
    topics_from_swarm_context,
)
from civrealm.civ_team.roles.advisors import call_advisor_subagent


@dataclass(frozen=True)
class SwarmAgentSpec:
    name: str
    instructions: str
    tools: List[str] = field(default_factory=list)
    handoffs: List[str] = field(default_factory=list)
    subagents: List[str] = field(default_factory=list)


SWARM_AGENT_SPECS: Dict[str, SwarmAgentSpec] = {
    "strategist": SwarmAgentSpec(
        name="strategist",
        instructions=(
            "Set long-horizon goals. Do not choose unit/city actions. "
            "Maintain explicit commitments through the plan ledger, revoke stale "
            "commitments with reasons, and hand off detailed treaty choice to "
            "diplomat and tech choice to science."
        ),
        tools=[
            "state_summary",
            "environment_frame",
            "decision_context",
            "government_plan",
            "government_context",
            "tensor_task_board",
            "agent_state",
            "office_persona",
            "freeciv_manual",
            "world_delta",
            "doctrine_journal",
            "plan_ledger",
            "foreign_relations",
            "fronts",
            "border_pressure",
            "cities_at_risk",
            "logistics_plan",
            "city_health_plan",
            "territory_plan",
            "opponent_beliefs",
            "subagent_reports",
            "strategic_flags",
            "verification_audit",
            "rollout_plan",
            "wargame_forecasts",
            "historical_doctrine",
            "training_priorities",
            "early_game_plan",
            "strategy_directive",
            "recent_events",
            "agent_memory",
        ],
        handoffs=["diplomat", "science"],
        subagents=[
            "settlement_planner",
            "cartographer_logistics",
            "territory_manager",
            "city_health_monitor",
            "mechanics_tutor",
            "strategy_tutor",
            "public_mood",
            "ambition_broker",
            "succession_council",
            "intelligence_director",
            "verification_auditor",
            "mcts_rollout_planner",
            "war_games_council",
            "historian_archivist",
            "training_director",
            "defense_planner",
            "research_planner",
            "economy_planner",
        ],
    ),
    "diplomat": SwarmAgentSpec(
        name="diplomat",
        instructions=(
            "Choose exact legal diplomacy actions using relation facts, "
            "reciprocity, and safety constraints."
        ),
        tools=[
            "environment_frame",
            "decision_context",
            "government_plan",
            "government_context",
            "tensor_task_board",
            "agent_state",
            "office_persona",
            "freeciv_manual",
            "strategy_directive",
            "world_delta",
            "doctrine_journal",
            "plan_ledger",
            "goal_vector",
            "foreign_relations",
            "fronts",
            "border_pressure",
            "opponent_beliefs",
            "subagent_reports",
            "strategic_flags",
            "verification_audit",
            "rollout_plan",
            "recent_events",
            "agent_memory",
        ],
        handoffs=["strategist"],
        subagents=[
            "intelligence_director",
            "diplomacy_review",
            "defense_planner",
            "public_mood",
            "verification_auditor",
        ],
    ),
    "science": SwarmAgentSpec(
        name="science",
        instructions=(
            "Choose exact legal technology actions from strategist priorities "
            "and current pressure."
        ),
        tools=[
            "environment_frame",
            "decision_context",
            "government_plan",
            "government_context",
            "tensor_task_board",
            "agent_state",
            "office_persona",
            "freeciv_manual",
            "strategy_directive",
            "world_delta",
            "plan_ledger",
            "goal_vector",
            "fronts",
            "subagent_reports",
            "strategic_flags",
            "rollout_plan",
            "historical_doctrine",
            "recent_events",
            "agent_memory",
        ],
        handoffs=["strategist"],
        subagents=["research_planner", "economy_planner", "strategy_tutor", "historian_archivist"],
    ),
}


def build_swarm_context(ctx: Any,
                        agent_name: str,
                        requested_tools: Iterable[str] | None = None
                        ) -> Dict[str, Any]:
    spec = SWARM_AGENT_SPECS[agent_name]
    previous_agent = getattr(ctx, "active_swarm_agent", None)
    setattr(ctx, "active_swarm_agent", agent_name)
    government_plan = _ensure_government_plan(ctx)
    government_context = context_for_recipient(ctx.blackboard, agent_name)
    delegation_plan = choose_subagents_for_agent(
        ctx,
        agent_name,
        _candidate_subagents(spec, government_plan),
        government_context,
    )
    selected_subagents = delegation_plan.get("selected_subagents", [])
    subagent_outputs = _invoke_subagents(ctx, spec, selected_subagents)
    manual_context = parent_manual_context(
        agent_name,
        selected_subagents or spec.subagents,
    )
    allowed = set(spec.tools)
    selected = list(requested_tools) if requested_tools is not None else list(spec.tools)
    outputs: Dict[str, Any] = {}
    denied: List[str] = []
    try:
        for tool_name in selected:
            if tool_name not in allowed:
                denied.append(tool_name)
                continue
            outputs[tool_name] = run_tool(ctx, tool_name)
    finally:
        if previous_agent is None:
            try:
                delattr(ctx, "active_swarm_agent")
            except AttributeError:
                pass
        else:
            setattr(ctx, "active_swarm_agent", previous_agent)

    context = {
        "agent": spec.name,
        "instructions": spec.instructions,
        "handoffs": list(spec.handoffs),
        "government_plan": government_plan,
        "government_context": government_context,
        "delegation_plan": delegation_plan,
        "subagents": list(selected_subagents),
        "available_subagents": list(spec.subagents),
        "subagent_outputs": subagent_outputs,
        "manual_context": manual_context,
        "tools": outputs,
        "denied_tools": denied,
    }
    ctx.blackboard.bump(f"swarm.agent.{agent_name}")
    ctx.blackboard.write_memory(
        namespace=f"swarm.{agent_name}",
        key=f"turn:{ctx.blackboard.turn}",
        value={
            "tools": sorted(outputs),
            "handoffs": list(spec.handoffs),
            "government_plan": {
                "agenda": government_plan.get("agenda"),
                "doctrine": government_plan.get("doctrine"),
            },
            "government_context": {
                "recipient": government_context.get("recipient"),
                "departments": government_context.get("departments", []),
                "ctrl_types": (
                    (government_context.get("legal_action_summary") or {})
                    .get("ctrl_types", [])
                ),
            },
            "delegation_plan": {
                "mode": delegation_plan.get("mode"),
                "selected_subagents": list(delegation_plan.get("selected_subagents") or []),
                "reason": delegation_plan.get("reason"),
            },
            "subagents": list(selected_subagents),
            "manual_context": manual_context,
            "denied_tools": denied,
        },
        writer=agent_name,
        tags=["swarm", "llm", agent_name],
    )
    ctx.blackboard.record_coordination(
        "swarm_context",
        {
            "agent": agent_name,
            "tools": sorted(outputs),
            "handoffs": list(spec.handoffs),
                "subagents": list(selected_subagents),
                "manual_context": manual_context,
                "delegation_mode": delegation_plan.get("mode"),
            "denied_tools": denied,
        },
    )
    return context


def render_swarm_context(context: Mapping[str, Any], max_chars: int = 1800) -> str:
    tools = context.get("tools") or {}
    per_tool_chars = max(120, min(260, max_chars // max(len(tools), 1)))
    topic_tokens = render_topic_tokens(
        topics_from_swarm_context(context),
        max_chars=max(480, max_chars // 2),
    )
    parts = [
        f"Swarm agent: {context.get('agent')}",
        f"Instructions: {context.get('instructions')}",
        f"Tool names: {sorted(tools)}",
        "Tool context:",
        f"manual_grounding / Freeciv manual grounding: {_compact_tool_value(context.get('manual_context'), 260)}",
        f"Delegation: {_compact_tool_value(context.get('delegation_plan'), 240)}",
        f"Called subagents: {context.get('subagents')}",
        f"Government plan: {_compact_tool_value(context.get('government_plan'), 180)}",
        f"Scoped context: {_compact_tool_value(context.get('government_context'), 180)}",
        "Semantic topic tokens:",
        topic_tokens,
        f"Allowed handoffs: {context.get('handoffs')}",
    ]
    for name, value in tools.items():
        parts.append(f"- {name}: {_compact_tool_value(value, per_tool_chars)}")
    denied = context.get("denied_tools") or []
    if denied:
        parts.append(f"Denied tools: {denied}")
    text = "\n".join(parts)
    if len(text) > max_chars:
        return text[:max_chars] + "\n...<swarm context truncated>"
    return text


def _compact_tool_value(value: Any, max_chars: int) -> str:
    text = str(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...<tool truncated>"


def _invoke_subagents(ctx: Any,
                      spec: SwarmAgentSpec,
                      selected_subagents: Iterable[str]) -> Dict[str, Any]:
    subagents = list(selected_subagents)
    if not subagents:
        return {}

    def _payload_for(subagent: str) -> Dict[str, Any]:
        return {
            "requested_by": spec.name,
            "goal": ctx.blackboard.goals.as_dict(),
            "reason": "government_selected_swarm_context",
            "government_plan": {
                key: value
                for key, value in dict(getattr(ctx.blackboard, "government_plan", {}) or {}).items()
                if key in {"turn", "leader_title", "regime_style", "agenda", "doctrine", "reasoning"}
            },
            "context_slice": context_for_recipient(ctx.blackboard, subagent),
        }

    outputs: Dict[str, Any] = {}

    if len(subagents) > 1:
        ctx.blackboard.bump("swarm.subagent.batch.multi")
        ctx.blackboard.bump("swarm.subagent.batch_size_sum", len(subagents))
    if len(subagents) > 1 and _parallel_subagents_enabled():
        ctx.blackboard.bump("swarm.subagent.parallel.batch")
        ctx.blackboard.bump("swarm.subagent.parallel.subagents", len(subagents))
        import concurrent.futures as _fut
        max_workers = min(len(subagents), _parallel_subagents_max_workers())
        with _fut.ThreadPoolExecutor(max_workers=max_workers,
                                     thread_name_prefix="civteam-swarm") as pool:
            future_to_name = {
                pool.submit(call_advisor_subagent, ctx, name,
                            caller=spec.name, payload=_payload_for(name)): name
                for name in subagents
            }
            for future in _fut.as_completed(future_to_name):
                name = future_to_name[future]
                try:
                    outputs[name] = future.result()
                except Exception as exc:
                    ctx.blackboard.bump(f"subagent.error.{name}")
                    ctx.blackboard.log_event(
                        f"subagent {name} failed for {spec.name}: {exc!r}"
                    )
        # Preserve original deterministic key order in the returned mapping.
        return {name: outputs[name] for name in subagents if name in outputs}

    if len(subagents) > 1:
        ctx.blackboard.bump("swarm.subagent.serial.batch")
    for subagent in subagents:
        try:
            outputs[subagent] = call_advisor_subagent(
                ctx, subagent, caller=spec.name, payload=_payload_for(subagent)
            )
        except Exception as exc:
            ctx.blackboard.bump(f"subagent.error.{subagent}")
            ctx.blackboard.log_event(
                f"subagent {subagent} failed for {spec.name}: {exc!r}"
            )
    return outputs


def _parallel_subagents_enabled() -> bool:
    import os as _os
    return _os.getenv("CIVTEAM_PARALLEL_SUBAGENTS", "0").lower() in {
        "1", "true", "yes", "on",
    }


def _parallel_subagents_max_workers() -> int:
    import os as _os
    try:
        value = int(_os.getenv("CIVTEAM_PARALLEL_SUBAGENTS_WORKERS", "3"))
    except ValueError:
        return 3
    return max(1, min(8, value))


def _ensure_government_plan(ctx: Any) -> Dict[str, Any]:
    plan = getattr(ctx.blackboard, "government_plan", {}) or {}
    if isinstance(plan, dict) and plan.get("calls"):
        return plan
    try:
        return build_government_plan(ctx)
    except Exception as exc:
        ctx.blackboard.bump("government.plan.failed")
        ctx.blackboard.log_event(f"government plan failed for swarm: {exc!r}")
        return {}


def _candidate_subagents(spec: SwarmAgentSpec,
                        government_plan: Mapping[str, Any]) -> List[str]:
    allowed = set(spec.subagents)
    calls = government_plan.get("calls") if isinstance(government_plan, Mapping) else []
    selected = [
        str(row.get("subdepartment"))
        for row in (calls or [])
        if isinstance(row, Mapping) and str(row.get("subdepartment")) in allowed
    ]
    if not selected:
        selected = list(spec.subagents)
    out: List[str] = []
    for name in selected:
        if name not in out:
            out.append(name)
    return out
