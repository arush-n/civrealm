"""Jurisdictional context windows for government subtrees.

This module prevents every agent from seeing the whole Freeciv state by default.
The leader/cabinet layer builds scoped "briefing folders" that contain only the
facts, pressures, legal-action summaries, reports, and memories relevant to a
recipient's jurisdiction.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from civrealm.civ_team.knowledge.freeciv_manual import compact_manual_card
from civrealm.civ_team.runtime.domain_model.state_summary import legal_action_names
from civrealm.civ_team.strategy.environment_explainer import build_environment_frame


ROLE_CTRL_TYPES: Dict[str, Sequence[str]] = {
    "diplomat": ("dipl", "player"),
    "military": ("unit",),
    "engineer": ("unit",),
    "governor": ("city",),
    "science": ("tech",),
    "economy": ("gov", "player"),
}

DEPARTMENT_FACT_KEYS: Dict[str, Sequence[str]] = {
    "interior": ("cities", "units", "gold"),
    "defense": ("cities", "units", "enemy_units", "enemy_cities", "max_threat"),
    "science": ("cities", "gold"),
    "treasury": ("cities", "gold"),
    "foreign_affairs": ("visible_players", "enemy_units", "enemy_cities", "mean_trust", "max_threat"),
    "operations": ("cities", "units", "visible_players"),
}

DEPARTMENT_AFFORDANCE_KEYS: Dict[str, Sequence[str]] = {
    "interior": ("can_found_city", "can_improve_land", "can_choose_production"),
    "defense": ("can_choose_production", "can_diplomacy"),
    "science": ("can_choose_tech",),
    "treasury": ("can_choose_production",),
    "foreign_affairs": ("can_diplomacy",),
    "operations": ("ctrl_types", "actor_counts"),
}

DEPARTMENT_PRESSURE_KEYS: Dict[str, Sequence[str]] = {
    "interior": ("expansion", "development"),
    "defense": ("defense", "diplomacy"),
    "science": ("science", "development"),
    "treasury": ("development", "science"),
    "foreign_affairs": ("diplomacy", "defense"),
    "operations": ("expansion", "defense", "science", "diplomacy", "development"),
}


class LegalActionActorSummary(BaseModel):
    """Bounded legal-action sample for one actor on a control surface."""

    model_config = ConfigDict(extra="forbid")

    actor_id: str
    legal_count: int
    sample_actions: List[str] = Field(default_factory=list)


class LegalActionSummary(BaseModel):
    """Small legal-action view scoped to a recipient's jurisdiction."""

    model_config = ConfigDict(extra="forbid")

    ctrl_types: List[str] = Field(default_factory=list)
    actor_counts: Dict[str, int] = Field(default_factory=dict)
    actors: Dict[str, List[LegalActionActorSummary]] = Field(default_factory=dict)
    omitted_actor_counts: Dict[str, int] = Field(default_factory=dict)


class GovernmentContextSlice(BaseModel):
    """Pydantic JSON contract for one recipient's scoped briefing folder."""

    model_config = ConfigDict(extra="forbid")

    turn: int
    recipient: str
    departments: List[str]
    subdepartments: List[str]
    executor_roles: List[str]
    purpose: str
    goal_slice: Dict[str, Any]
    environment: Dict[str, Any]
    pressures: Dict[str, float]
    relevant_facts: Dict[str, Any]
    relevant_affordances: Dict[str, Any]
    phase_state: Dict[str, Dict[str, Any]]
    legal_action_summary: LegalActionSummary
    report_cues: Dict[str, Any] = Field(default_factory=dict)
    memory_cues: List[Dict[str, Any]] = Field(default_factory=list)
    tensor_task_brief: List[Dict[str, Any]] = Field(default_factory=list)
    manual_briefing: Dict[str, Any] = Field(default_factory=dict)
    political_structure: Dict[str, Any] = Field(default_factory=dict)
    excluded_state: Dict[str, bool] = Field(default_factory=dict)


def split_context_for_plan(ctx: Any,
                           plan: Mapping[str, Any],
                           *,
                           max_actors_per_ctrl: int = 4,
                           max_actions_per_actor: int = 5) -> Dict[str, Dict[str, Any]]:
    """Build validated context slices for called subdepartments and executors."""

    calls = [dict(row) for row in plan.get("calls", []) if isinstance(row, Mapping)]
    if not calls:
        return {}
    recipients: Dict[str, List[Dict[str, Any]]] = {"strategist": list(calls)}
    for call in calls:
        subdepartment = str(call.get("subdepartment") or "")
        if subdepartment:
            recipients.setdefault(subdepartment, []).append(call)
        for role in call.get("executor_roles") or []:
            recipients.setdefault(str(role), []).append(call)

    return {
        recipient: _build_context_slice(
            ctx,
            plan,
            recipient,
            recipient_calls,
            max_actors_per_ctrl=max_actors_per_ctrl,
            max_actions_per_actor=max_actions_per_actor,
        ).model_dump(mode="json")
        for recipient, recipient_calls in sorted(recipients.items())
    }


def context_for_recipient(blackboard: Any, recipient: str) -> Dict[str, Any]:
    """Read a recipient-specific context slice from the blackboard."""

    contexts = getattr(blackboard, "government_contexts", {}) or {}
    if not isinstance(contexts, Mapping):
        return {}
    return dict(contexts.get(str(recipient), {}) or {})


def _build_context_slice(ctx: Any,
                         plan: Mapping[str, Any],
                         recipient: str,
                         calls: Sequence[Mapping[str, Any]],
                         *,
                         max_actors_per_ctrl: int,
                         max_actions_per_actor: int) -> GovernmentContextSlice:
    frame = build_environment_frame(ctx.info or {}, ctx.observation, ctx.blackboard).to_dict()
    departments = _dedupe(str(call.get("department")) for call in calls)
    subdepartments = _dedupe(str(call.get("subdepartment")) for call in calls)
    executor_roles = _dedupe(
        str(role)
        for call in calls
        for role in (call.get("executor_roles") or [])
    )
    ctrl_types = _ctrl_types_for_calls(calls, recipient)
    facts = _select_keys(frame.get("facts") or {}, _keys_for_departments(DEPARTMENT_FACT_KEYS, departments))
    affordances = _select_keys(
        frame.get("affordances") or {},
        _keys_for_departments(DEPARTMENT_AFFORDANCE_KEYS, departments),
    )
    pressures = _select_float_keys(
        frame.get("pressures") or {},
        _keys_for_departments(DEPARTMENT_PRESSURE_KEYS, departments),
    )
    legal_summary = _legal_action_summary(
        ctx.info or {},
        ctrl_types,
        max_actors_per_ctrl=max_actors_per_ctrl,
        max_actions_per_actor=max_actions_per_actor,
    )
    return GovernmentContextSlice(
        turn=int(plan.get("turn", frame.get("turn", 0)) or 0),
        recipient=str(recipient),
        departments=departments,
        subdepartments=subdepartments,
        executor_roles=executor_roles,
        purpose="; ".join(_dedupe(str(call.get("reason", "")) for call in calls if call.get("reason"))),
        goal_slice=_goal_slice(ctx.blackboard.goals.as_dict(), departments),
        environment={
            "phase": frame.get("phase"),
            "summary": frame.get("summary"),
            "risks": _filter_terms(frame.get("risks") or [], departments),
            "opportunities": _filter_terms(frame.get("opportunities") or [], departments),
        },
        pressures=pressures,
        relevant_facts=facts,
        relevant_affordances=affordances,
        phase_state=_phase_state(
            frame,
            departments,
            subdepartments,
            legal_summary,
            plan.get("political_structure") or {},
        ),
        legal_action_summary=legal_summary,
        report_cues=_report_cues(ctx.blackboard, subdepartments),
        memory_cues=_memory_cues(ctx.blackboard, recipient, departments, subdepartments),
        tensor_task_brief=_tensor_task_brief(ctx.blackboard, recipient, executor_roles),
        manual_briefing=compact_manual_card(str(recipient)),
        political_structure=dict(plan.get("political_structure") or {}),
        excluded_state={
            "raw_observation": True,
            "full_available_actions": True,
            "full_memory": True,
            "unrelated_departments": True,
        },
    )


def _phase_state(frame: Mapping[str, Any],
                 departments: Sequence[str],
                 subdepartments: Sequence[str],
                 legal_summary: LegalActionSummary,
                 political_structure: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Pass bounded game state at the phases where agents need it."""

    return {
        "observe": {
            "phase": frame.get("phase"),
            "summary": frame.get("summary"),
            "facts": _select_keys(
                frame.get("facts") or {},
                _keys_for_departments(DEPARTMENT_FACT_KEYS, departments),
            ),
        },
        "orient": {
            "pressures": _select_float_keys(
                frame.get("pressures") or {},
                _keys_for_departments(DEPARTMENT_PRESSURE_KEYS, departments),
            ),
            "risks": _filter_terms(frame.get("risks") or [], departments),
            "opportunities": _filter_terms(frame.get("opportunities") or [], departments),
        },
        "delegate": {
            "departments": list(departments),
            "candidate_subdepartments": list(subdepartments),
            "political_structure": political_structure.get("name"),
        },
        "execute": {
            "legal_ctrl_types": list(legal_summary.ctrl_types),
            "actor_counts": dict(legal_summary.actor_counts),
            "omitted_actor_counts": dict(legal_summary.omitted_actor_counts),
        },
    }


def _ctrl_types_for_calls(calls: Sequence[Mapping[str, Any]],
                          recipient: str) -> List[str]:
    if recipient in ROLE_CTRL_TYPES:
        return list(ROLE_CTRL_TYPES[recipient])
    ctrl_types: List[str] = []
    for call in calls:
        for role in call.get("executor_roles") or []:
            ctrl_types.extend(ROLE_CTRL_TYPES.get(str(role), ()))
    return _dedupe(ctrl_types)


def _legal_action_summary(info: Mapping[str, Any],
                          ctrl_types: Sequence[str],
                          *,
                          max_actors_per_ctrl: int,
                          max_actions_per_actor: int) -> LegalActionSummary:
    available = info.get("available_actions") or {}
    actors_by_ctrl: Dict[str, List[LegalActionActorSummary]] = {}
    actor_counts: Dict[str, int] = {}
    omitted: Dict[str, int] = {}
    for ctrl in ctrl_types:
        actor_map = available.get(ctrl) or {}
        if not isinstance(actor_map, Mapping):
            continue
        rows: List[LegalActionActorSummary] = []
        actor_items = list(actor_map.items())
        actor_counts[str(ctrl)] = len(actor_items)
        omitted[str(ctrl)] = max(0, len(actor_items) - max_actors_per_ctrl)
        for actor_id, action_dict in actor_items[:max_actors_per_ctrl]:
            try:
                legal = legal_action_names(dict(info), str(ctrl), actor_id, action_dict)
            except Exception:
                legal = [str(name) for name, ok in (action_dict or {}).items() if ok]
            rows.append(LegalActionActorSummary(
                actor_id=str(actor_id),
                legal_count=len(legal),
                sample_actions=[str(name) for name in legal[:max_actions_per_actor]],
            ))
        if rows:
            actors_by_ctrl[str(ctrl)] = rows
    return LegalActionSummary(
        ctrl_types=sorted(actors_by_ctrl),
        actor_counts=actor_counts,
        actors=actors_by_ctrl,
        omitted_actor_counts=omitted,
    )


def _goal_slice(goal: Mapping[str, Any], departments: Sequence[str]) -> Dict[str, Any]:
    weights = {
        "expansion_weight": _number(goal.get("expansion_weight", goal.get("expansion", 0.0))),
        "military_weight": _number(goal.get("military_weight", goal.get("military", 0.0))),
        "tech_weight": _number(goal.get("tech_weight", goal.get("tech", 0.0))),
        "diplomacy_weight": _number(goal.get("diplomacy_weight", goal.get("diplomacy", 0.0))),
    }
    relevant = {
        "interior": ("expansion_weight",),
        "defense": ("military_weight",),
        "science": ("tech_weight",),
        "treasury": ("tech_weight", "expansion_weight"),
        "foreign_affairs": ("diplomacy_weight", "military_weight"),
        "operations": tuple(weights),
    }
    wanted = _dedupe(key for dept in departments for key in relevant.get(dept, ()))
    return {
        "weights": {key: weights[key] for key in wanted if key in weights},
        "focus": {
            key: goal.get(key)
            for key in ("primary_rival", "tech_focus", "build_focus", "stance", "notes")
            if goal.get(key)
        },
    }


def _report_cues(blackboard: Any, subdepartments: Sequence[str]) -> Dict[str, Any]:
    reports = getattr(blackboard, "subagent_reports", {}) or {}
    return {
        name: _compact_mapping(report)
        for name, report in reports.items()
        if str(name) in set(subdepartments) and isinstance(report, Mapping)
    }


def _tensor_task_brief(blackboard: Any,
                       recipient: str,
                       executor_roles: Sequence[str],
                       limit: int = 5) -> List[Dict[str, Any]]:
    board = getattr(blackboard, "tensor_task_board", {}) or {}
    role_set = set(str(role) for role in executor_roles)
    out: List[Dict[str, Any]] = []
    for task in board.get("tasks", []):
        if not isinstance(task, Mapping):
            continue
        if str(task.get("role")) == str(recipient) or str(task.get("tensor_agent")) == str(recipient) or str(task.get("role")) in role_set:
            out.append({
                "task_id": task.get("task_id"),
                "role": task.get("role"),
                "tensor_agent": task.get("tensor_agent"),
                "horizon": task.get("horizon"),
                "priority": task.get("priority"),
                "objective": task.get("objective"),
                "directive": task.get("directive"),
                "expected_action_categories": list(task.get("expected_action_categories") or []),
            })
        if len(out) >= limit:
            break
    return out


def _memory_cues(blackboard: Any,
                 recipient: str,
                 departments: Sequence[str],
                 subdepartments: Sequence[str],
                 limit: int = 4) -> List[Dict[str, Any]]:
    if hasattr(blackboard, "query_memory_for_agent"):
        return blackboard.query_memory_for_agent(
            str(recipient),
            departments=list(departments),
            subdepartments=list(subdepartments),
            purpose="scoped government context",
            tags=["government", "strategy"],
            limit=limit,
        )
    return []


def _filter_terms(values: Iterable[Any], departments: Sequence[str]) -> List[str]:
    text_values = [str(value) for value in values]
    if not text_values:
        return []
    keywords = {
        "interior": ("city", "settle", "worker", "growth", "expand"),
        "defense": ("military", "threat", "enemy", "overrun", "defense"),
        "science": ("tech", "science", "research"),
        "treasury": ("economy", "gold", "tax", "science", "production"),
        "foreign_affairs": ("diplomacy", "trust", "contact", "treaty"),
        "operations": ("legal", "throughput", "budget"),
    }
    wanted = tuple(word for dept in departments for word in keywords.get(dept, ()))
    filtered = [
        value for value in text_values
        if not wanted or any(word in value.lower() for word in wanted)
    ]
    return filtered or text_values[:2]


def _keys_for_departments(registry: Mapping[str, Sequence[str]],
                          departments: Sequence[str]) -> List[str]:
    return _dedupe(key for dept in departments for key in registry.get(dept, ()))


def _select_keys(values: Mapping[str, Any], keys: Sequence[str]) -> Dict[str, Any]:
    return {key: values.get(key) for key in keys if key in values}


def _select_float_keys(values: Mapping[str, Any], keys: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in keys:
        if key not in values:
            continue
        try:
            out[key] = float(values[key])
        except (TypeError, ValueError):
            continue
    return out


def _compact_mapping(value: Mapping[str, Any]) -> Dict[str, Any]:
    return {str(key): _compact(item) for key, item in value.items()}


def _compact(value: Any, max_text: int = 240) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _compact(item, max_text=max_text)
            for key, item in list(value.items())[:8]
        }
    if isinstance(value, list):
        return [_compact(item, max_text=max_text) for item in value[:8]]
    text = str(value)
    return text if len(text) <= max_text else text[:max_text] + "..."


def _dedupe(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
