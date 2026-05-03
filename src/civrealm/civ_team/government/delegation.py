"""Agent-local delegation decisions over scoped government context.

The leader narrows the institution-level agenda, but the active LLM agent still
decides whether to call a subagent or process the briefing itself. That mirrors
tool-use agents: observe a scoped state, reason about missing expertise, then
invoke only the relevant tool/subagent.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

from pydantic import BaseModel, ConfigDict, Field

from civrealm.civ_team.architecture.information_flow import InformationSignal


class DelegationDecision(BaseModel):
    """One candidate subagent decision."""

    model_config = ConfigDict(extra="forbid")

    subagent: str
    call: bool
    score: float
    reason: str


class AgentDelegationPlan(BaseModel):
    """Pydantic JSON contract for agent-level subagent routing."""

    model_config = ConfigDict(extra="forbid")

    turn: int
    agent: str
    mode: str
    selected_subagents: List[str] = Field(default_factory=list)
    rejected_subagents: List[str] = Field(default_factory=list)
    decisions: List[DelegationDecision] = Field(default_factory=list)
    phase: str = "unknown"
    state_used: Dict[str, Any] = Field(default_factory=dict)
    policy: str = "rules"
    policy_score: float | None = None
    policy_path: str = ""
    reason: str = ""


def choose_subagents_for_agent(ctx: Any,
                               agent_name: str,
                               available_subagents: Iterable[str],
                               government_context: Mapping[str, Any],
                               *,
                               max_subagents: int = 2,
                               use_learned_policy: bool | None = None,
                               policy_path: str | Path | None = None) -> Dict[str, Any]:
    """Let the active agent choose subagents from its own scoped context."""

    available = [str(name) for name in available_subagents]
    context = dict(government_context or {})
    decisions = [
        _decision_for_subagent(agent_name, subagent, context)
        for subagent in available
    ]
    routing = _route_with_policy(
        ctx,
        str(agent_name),
        context,
        decisions,
        max_subagents=max_subagents,
        use_learned_policy=use_learned_policy,
        policy_path=policy_path,
    )
    selected = list(routing["selected_subagents"])
    mode = "delegate" if selected else "process_self"
    plan = AgentDelegationPlan(
        turn=int(context.get("turn", getattr(ctx.blackboard, "turn", 0)) or 0),
        agent=str(agent_name),
        mode=mode,
        selected_subagents=selected,
        rejected_subagents=[name for name in available if name not in selected],
        decisions=list(routing["decisions"]),
        phase=str((context.get("environment") or {}).get("phase", "unknown")),
        state_used=_state_used(context),
        policy=str(routing["policy"]),
        policy_score=routing.get("policy_score"),
        policy_path=str(routing.get("policy_path") or ""),
        reason=_plan_reason(agent_name, mode, selected, context, str(routing["policy"])),
    )
    data = plan.model_dump(mode="json")
    _record_delegation(ctx, agent_name, data)
    return data


def _route_with_policy(ctx: Any,
                       agent_name: str,
                       context: Mapping[str, Any],
                       decisions: List[DelegationDecision],
                       *,
                       max_subagents: int,
                       use_learned_policy: bool | None,
                       policy_path: str | Path | None) -> Dict[str, Any]:
    ranked_rule_calls = sorted(
        (decision for decision in decisions if decision.call),
        key=lambda decision: decision.score,
        reverse=True,
    )
    rule_selected = [decision.subagent for decision in ranked_rule_calls[:max_subagents]]
    enabled = _learned_policy_enabled(use_learned_policy, policy_path)
    if not enabled:
        return {
            "policy": "rules",
            "policy_score": None,
            "policy_path": "",
            "decisions": decisions,
            "selected_subagents": rule_selected,
        }

    resolved_path = _delegation_policy_path(policy_path)
    policy = _load_learned_policy(ctx, resolved_path)
    if policy is None:
        return {
            "policy": "rules_fallback_missing_learned",
            "policy_score": None,
            "policy_path": str(resolved_path),
            "decisions": decisions,
            "selected_subagents": rule_selected,
        }

    example = _delegation_example(ctx, agent_name, context)
    score = float(policy.score(example))
    learned_mode = policy.predict_mode(example)
    if learned_mode == "process_self":
        learned_decisions = [
            decision.model_copy(update={"call": False, "reason": f"{decision.reason}; learned policy chose process_self"})
            for decision in decisions
        ]
        return {
            "policy": "learned",
            "policy_score": round(score, 6),
            "policy_path": str(resolved_path),
            "decisions": learned_decisions,
            "selected_subagents": [],
        }

    candidates = sorted(decisions, key=lambda decision: decision.score, reverse=True)
    selected = [
        decision.subagent
        for decision in candidates
        if decision.score > 0.0
    ][:max_subagents]
    selected_set = set(selected)
    learned_decisions = [
        decision.model_copy(update={
            "call": decision.subagent in selected_set,
            "reason": f"{decision.reason}; learned policy chose delegate",
        })
        for decision in decisions
    ]
    return {
        "policy": "learned",
        "policy_score": round(score, 6),
        "policy_path": str(resolved_path),
        "decisions": learned_decisions,
        "selected_subagents": selected,
    }


def _decision_for_subagent(agent: str,
                           subagent: str,
                           context: Mapping[str, Any]) -> DelegationDecision:
    pressures = context.get("pressures") or {}
    affordances = context.get("relevant_affordances") or {}
    departments = set(context.get("departments") or [])
    score = 0.0
    reasons: List[str] = []
    if not context:
        return DelegationDecision(
            subagent=subagent,
            call=False,
            score=0.0,
            reason="no scoped government context; process locally",
        )

    if subagent == "settlement_planner":
        score += _num(pressures, "expansion")
        if affordances.get("can_found_city") or affordances.get("can_choose_production"):
            score += 0.35
            reasons.append("settlement/legal-production affordance")
        if "interior" in departments:
            score += 0.25
            reasons.append("interior agenda")
    elif subagent == "cartographer_logistics":
        score += _num(pressures, "expansion") * 0.9
        if affordances.get("can_found_city") or affordances.get("can_improve_land"):
            score += 0.30
            reasons.append("map/logistics affordance")
        if "interior" in departments:
            score += 0.25
            reasons.append("interior needs route and frontier context")
    elif subagent == "territory_manager":
        score += max(_num(pressures, "expansion"), _num(pressures, "development"))
        if affordances.get("can_found_city") or affordances.get("can_improve_land"):
            score += 0.35
            reasons.append("territory action surface exists")
        if "interior" in departments:
            score += 0.25
            reasons.append("interior needs local territory work orders")
    elif subagent == "city_health_monitor":
        score += max(_num(pressures, "development"), _num(pressures, "expansion") * 0.5)
        if affordances.get("can_choose_production"):
            score += 0.35
            reasons.append("city production surface needs health/growth context")
        if {"interior", "treasury"}.intersection(departments):
            score += 0.20
            reasons.append("city health can constrain growth and economy")
    elif subagent == "defense_planner":
        score += _num(pressures, "defense")
        if "defense" in departments or "foreign_affairs" in departments:
            score += 0.25
            reasons.append("security or diplomacy agenda")
    elif subagent == "intelligence_director":
        score += max(_num(pressures, "diplomacy"), _num(pressures, "defense") * 0.8)
        if {"foreign_affairs", "defense"}.intersection(departments):
            score += 0.35
            reasons.append("rival belief state is needed before negotiation or mobilization")
    elif subagent == "research_planner":
        score += _num(pressures, "science")
        if affordances.get("can_choose_tech") or "science" in departments:
            score += 0.30
            reasons.append("tech decision surface")
    elif subagent == "economy_planner":
        score += max(_num(pressures, "development"), _num(pressures, "science") * 0.7)
        if "treasury" in departments:
            score += 0.30
            reasons.append("treasury agenda")
    elif subagent == "mechanics_tutor":
        score += _num(pressures, "expansion") * 0.8
        if "interior" in departments:
            score += 0.25
            reasons.append("interior needs gameplay mechanics briefing")
    elif subagent == "strategy_tutor":
        score += max(
            _num(pressures, "expansion"),
            _num(pressures, "defense") * 0.8,
            _num(pressures, "science") * 0.7,
        )
        if {"interior", "science", "defense"}.intersection(departments):
            score += 0.20
            reasons.append("long-horizon doctrine question")
    elif subagent == "public_mood":
        score += max(_num(pressures, "development"), _num(pressures, "defense") * 0.6)
        if {"interior", "treasury"}.intersection(departments):
            score += 0.25
            reasons.append("domestic consent may constrain execution")
    elif subagent == "ambition_broker":
        score += 0.25 if "operations" in departments else 0.05
        if context.get("latent_requests"):
            score += 0.20
            reasons.append("latent requests may reflect faction or career pressure")
    elif subagent == "succession_council":
        score += 0.25 if "operations" in departments else 0.05
        phase_state = context.get("phase_state") or {}
        if phase_state:
            score += 0.10
            reasons.append("regime continuity should be checked against current phase")
    elif subagent == "verification_auditor":
        score += 0.35 if "operations" in departments else 0.10
        if context.get("report_cues"):
            score += 0.15
            reasons.append("reports need outcome/source verification")
    elif subagent == "mcts_rollout_planner":
        score += max(
            _num(pressures, "expansion"),
            _num(pressures, "defense"),
            _num(pressures, "science"),
            _num(pressures, "diplomacy"),
        ) * 0.85
        if {"operations", "interior", "defense"}.intersection(departments):
            score += 0.20
            reasons.append("bounded future-state rollout can rank agenda pressure")
    elif subagent == "war_games_council":
        score += max(
            _num(pressures, "expansion"),
            _num(pressures, "defense"),
            _num(pressures, "science"),
            _num(pressures, "diplomacy"),
        ) * 0.75
        if "operations" in departments:
            score += 0.20
            reasons.append("operations requested abstract agenda forecast")
    elif subagent == "historian_archivist":
        score += 0.25 if {"operations", "science"}.intersection(departments) else 0.05
        if context.get("memory_cues"):
            score += 0.20
            reasons.append("memory cues need doctrine compression")
    elif subagent == "training_director":
        score += 0.30 if "operations" in departments else 0.05
        reasons.append("trace/source counters may indicate executor curriculum gaps")
    elif subagent == "diplomacy_review":
        score += max(_num(pressures, "diplomacy"), _num(pressures, "defense") * 0.8)
        if "foreign_affairs" in departments or affordances.get("can_diplomacy"):
            score += 0.30
            reasons.append("diplomacy action needs reviewer pass")
    else:
        score += 0.15 if subagent in set(context.get("subdepartments") or []) else 0.0

    threshold = _threshold_for_agent(agent, subagent)
    call = score >= threshold
    if not reasons:
        reasons.append("local context is sufficient" if not call else "subagent is context-relevant")
    return DelegationDecision(
        subagent=subagent,
        call=call,
        score=round(score, 4),
        reason="; ".join(reasons),
    )


def _threshold_for_agent(agent: str, subagent: str) -> float:
    if agent == "strategist":
        return 0.50 if subagent in {"strategy_tutor", "public_mood", "territory_manager", "city_health_monitor"} else 0.55
    if agent == "diplomat":
        return 0.45 if subagent in {"defense_planner", "diplomacy_review", "intelligence_director"} else 0.65
    if agent == "science":
        return 0.45 if subagent == "research_planner" else 0.60
    return 0.60


def _record_delegation(ctx: Any, agent_name: str, plan: Mapping[str, Any]) -> None:
    bb = ctx.blackboard
    if not hasattr(bb, "government_delegations"):
        return
    bb.government_delegations[str(agent_name)] = dict(plan)
    bb.agent_states.update_from_delegation(str(agent_name), plan)
    bb.bump(f"delegation.mode.{plan.get('mode')}")
    bb.bump(f"delegation.policy.{plan.get('policy', 'rules')}")
    for subagent in plan.get("selected_subagents") or []:
        bb.bump(f"delegation.call.{agent_name}.{subagent}")
    bb.record_coordination(
        "agent_delegation",
        {
            "agent": agent_name,
            "mode": plan.get("mode"),
            "selected_subagents": list(plan.get("selected_subagents") or []),
        },
    )
    bb.write_memory(
        namespace=f"delegation.{agent_name}",
        key=f"turn:{bb.turn}",
        value=dict(plan),
        writer=str(agent_name),
        tags=["delegation", str(agent_name), str(plan.get("mode"))],
    )
    bb.publish_signal(InformationSignal(
        "government.delegation",
        str(agent_name),
        int(plan.get("turn", bb.turn) or bb.turn),
        dict(plan),
        recipient="government_leader",
        provenance=("government.delegation",),
        tags=("government", "delegation", str(agent_name)),
    ))


def _state_used(context: Mapping[str, Any]) -> Dict[str, Any]:
    legal = context.get("legal_action_summary") or {}
    return {
        "departments": list(context.get("departments") or []),
        "subdepartments": list(context.get("subdepartments") or []),
        "pressures": dict(context.get("pressures") or {}),
        "affordances": dict(context.get("relevant_affordances") or {}),
        "legal_ctrl_types": list(legal.get("ctrl_types") or []),
        "phase_state_keys": sorted((context.get("phase_state") or {}).keys()),
    }


def _plan_reason(agent: str,
                 mode: str,
                 selected: List[str],
                 context: Mapping[str, Any],
                 policy: str = "rules") -> str:
    phase = (context.get("environment") or {}).get("phase", "unknown")
    if mode == "delegate":
        return f"{agent} delegates during phase={phase} to {', '.join(selected)} via {policy}"
    return f"{agent} processes phase={phase} locally via {policy}"


def _num(values: Mapping[str, Any], key: str) -> float:
    try:
        return float(values.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def _learned_policy_enabled(use_learned_policy: bool | None,
                            policy_path: str | Path | None) -> bool:
    if use_learned_policy is not None:
        return bool(use_learned_policy)
    if policy_path is not None:
        return True
    value = os.environ.get("CIVTEAM_LEARNED_DELEGATION", "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _delegation_policy_path(policy_path: str | Path | None) -> Path:
    raw = policy_path or os.environ.get("CIVTEAM_DELEGATION_POLICY") or "ckpts/civ_team/delegation_policy.json"
    return Path(raw)


def _load_learned_policy(ctx: Any, path: Path) -> Any:
    try:
        resolved = path.resolve()
        mtime = resolved.stat().st_mtime
        return _load_learned_policy_cached(str(resolved), mtime)
    except Exception as exc:
        bb = getattr(ctx, "blackboard", None)
        if bb is not None and hasattr(bb, "bump"):
            bb.bump("delegation.policy_fallback.missing_learned")
            if hasattr(bb, "log_event"):
                bb.log_event(f"learned delegation policy unavailable: {path} ({type(exc).__name__})")
        return None


@lru_cache(maxsize=4)
def _load_learned_policy_cached(path: str, mtime: float) -> Any:
    del mtime
    from civrealm.civ_team.train.delegation import LinearDelegationPolicy

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return LinearDelegationPolicy.from_dict(data)


def _delegation_example(ctx: Any,
                        agent_name: str,
                        context: Mapping[str, Any]) -> Dict[str, Any]:
    agent_state = {}
    store = getattr(getattr(ctx, "blackboard", None), "agent_states", None)
    if store is not None and hasattr(store, "get"):
        agent_state = dict(store.get(agent_name) or {})
    counters = agent_state.get("counters") if isinstance(agent_state.get("counters"), Mapping) else {}
    legal = context.get("legal_action_summary") if isinstance(context.get("legal_action_summary"), Mapping) else {}
    return {
        "role": agent_name,
        "phase": str((context.get("environment") or {}).get("phase", "unknown")),
        "departments": list(context.get("departments") or []),
        "pressures": dict(context.get("pressures") or {}),
        "legal_ctrl_types": list(legal.get("ctrl_types") or []),
        "agent_counters": dict(counters),
    }
