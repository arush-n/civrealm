"""Leader-level government orchestration for each decision surface."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

from civrealm.civ_team.architecture.information_flow import InformationSignal
from civrealm.civ_team.government.cabinet import (
    CABINET_DEPARTMENTS,
    GovernmentCall,
    GovernmentPlan,
)
from civrealm.civ_team.government.context_splitter import split_context_for_plan
from civrealm.civ_team.government.political_structures import (
    choose_political_structure,
)
from civrealm.civ_team.government.review import (
    open_latent_requests,
    request_pressure,
)
from civrealm.civ_team.strategy.environment_explainer import build_environment_frame
from civrealm.civ_team.strategy.task_board import build_tensor_task_board


class GovernmentLeaderOrchestrator:
    """President/dictator/leader that routes work to cabinet departments.

    The leader is not an env actor. It chooses a small set of departments to
    consult and writes that tree to shared state for LLM and tensor consumers.
    """

    def __init__(self, leader_title: str = "president",
                 regime_style: str = "cabinet_directive"):
        self.leader_title = leader_title
        self.regime_style = regime_style

    def plan(self, ctx: Any) -> GovernmentPlan:
        frame = build_environment_frame(ctx.info or {}, ctx.observation, ctx.blackboard).to_dict()
        goal = ctx.blackboard.goals.as_dict()
        latent_requests = open_latent_requests(ctx.blackboard)
        council = _council_decision(ctx.blackboard)
        scores = _department_scores(frame, goal, latent_requests, council)
        structure = choose_political_structure(frame, goal, scores)
        calls = _select_calls(scores, frame, goal, latent_requests)
        skipped = tuple(
            name for name in CABINET_DEPARTMENTS
            if name not in {call.department for call in calls}
        )
        agenda = _agenda_from_council(council) or _agenda_from_scores(scores)
        doctrine = _doctrine_from_council(council) or _doctrine_from_goal(goal)
        return GovernmentPlan(
            turn=int(frame.get("turn", getattr(ctx.blackboard, "turn", 0)) or 0),
            leader_title=self.leader_title,
            regime_style=str(structure.get("name") or self.regime_style),
            agenda=agenda,
            doctrine=doctrine,
            calls=tuple(calls),
            skipped_departments=skipped,
            reasoning=_reasoning(frame, goal, agenda, calls),
            political_structure=structure,
            latent_requests=tuple(latent_requests),
            council_decision=council,
        )

    def publish(self, ctx: Any, plan: GovernmentPlan) -> Dict[str, Any]:
        data = plan.as_dict()
        bb = ctx.blackboard
        task_board = build_tensor_task_board(ctx, data)
        data["tensor_task_count"] = len(task_board.get("tasks") or [])
        data["tensor_task_agents"] = sorted({
            str(task.get("tensor_agent"))
            for task in task_board.get("tasks", [])
        })
        contexts = split_context_for_plan(ctx, data)
        data["context_keys"] = sorted(contexts)
        bb.set_shared_state("government_contexts", contexts, "government_leader")
        bb.set_shared_state("government_plan", data, "government_leader")
        for recipient, context in contexts.items():
            bb.agent_states.update_from_context(recipient, context)
        bb.bump(f"government.agenda.{plan.agenda}")
        bb.bump(f"government.doctrine.{plan.doctrine}")
        if plan.political_structure.get("name"):
            bb.bump(f"government.structure.{plan.political_structure['name']}")
        for request in plan.latent_requests:
            bb.bump(f"government.latent_request.{request.get('request_type', 'unknown')}")
        seen_departments = set()
        for call in plan.calls:
            if call.department not in seen_departments:
                bb.bump(f"government.department.{call.department}")
                seen_departments.add(call.department)
            bb.bump(f"government.subdepartment.{call.subdepartment}")
            bb.record_handoff(
                plan.leader_title,
                call.subdepartment,
                "government_call",
                call.as_dict(),
                reason=call.reason,
                provenance=["government.orchestrator"],
            )
        bb.write_memory(
            namespace="government",
            key=f"turn:{plan.turn}",
            value=data,
            writer="government_leader",
            tags=["government", plan.agenda, plan.doctrine],
            allow_cross_writer=True,
        )
        bb.publish_signal(InformationSignal(
            "government.plan",
            "government_leader",
            plan.turn,
            data,
            provenance=("government.orchestrator",),
            tags=("government", plan.agenda, plan.doctrine),
        ))
        for recipient, context in contexts.items():
            bb.publish_signal(InformationSignal(
                "government.context",
                "government_leader",
                plan.turn,
                context,
                recipient=recipient,
                provenance=("government.context_splitter",),
                tags=("government", "context", recipient),
            ))
        bb.record_coordination(
            "government_plan",
            {
                "agenda": plan.agenda,
                "doctrine": plan.doctrine,
                "calls": [call.subdepartment for call in plan.calls],
                "context_keys": sorted(contexts),
            },
        )
        return data


def build_government_plan(ctx: Any,
                          leader_title: str = "president",
                          regime_style: str = "cabinet_directive") -> Dict[str, Any]:
    orchestrator = GovernmentLeaderOrchestrator(leader_title, regime_style)
    return orchestrator.publish(ctx, orchestrator.plan(ctx))


def _department_scores(frame: Mapping[str, Any],
                       goal: Mapping[str, Any],
                       latent_requests: List[Mapping[str, Any]] | None = None,
                       council: Mapping[str, Any] | None = None) -> Dict[str, float]:
    pressures = frame.get("pressures") or {}
    affordances = frame.get("affordances") or {}
    scores = {
        "interior": 0.55 * _num(goal, "expansion") + 0.45 * _num(pressures, "expansion"),
        "defense": 0.55 * _num(goal, "military") + 0.45 * _num(pressures, "defense"),
        "science": 0.55 * _num(goal, "tech") + 0.45 * _num(pressures, "science"),
        "treasury": 0.35 * _num(goal, "tech") + 0.35 * _num(pressures, "development") + 0.20,
        "foreign_affairs": 0.55 * _num(goal, "diplomacy") + 0.45 * _num(pressures, "diplomacy"),
        "operations": min(0.45, 0.15 + 0.05 * len(affordances.get("ctrl_types") or [])),
    }
    if affordances.get("can_found_city"):
        scores["interior"] += 0.25
    if affordances.get("can_diplomacy"):
        scores["foreign_affairs"] += 0.15
    if _num(pressures, "defense") >= 0.55:
        scores["defense"] += 0.35
    for department, boost in _council_department_boosts(council or {}).items():
        scores[department] += boost
    for department in CABINET_DEPARTMENTS:
        scores[department] += 0.30 * request_pressure(latent_requests or [], department)
    for request in latent_requests or []:
        for subdepartment in request.get("suggested_subdepartments") or []:
            owner = _department_for_subdepartment(str(subdepartment))
            if owner:
                scores[owner] += 0.20 * request_pressure([request], str(subdepartment))
    return {key: round(value, 4) for key, value in scores.items()}


def _select_calls(scores: Mapping[str, float],
                  frame: Mapping[str, Any],
                  goal: Mapping[str, Any],
                  latent_requests: List[Mapping[str, Any]] | None = None) -> List[GovernmentCall]:
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    selected = [name for name, score in ranked if score >= 0.42][:4]
    if "operations" not in selected:
        selected.append("operations")
    if not selected:
        selected = ["operations"]
    calls: List[GovernmentCall] = []
    for department_name in selected:
        dept = CABINET_DEPARTMENTS[department_name]
        subdepartments = _subdepartments_for_department(dept.name, frame, goal)
        for sub in subdepartments:
            calls.append(GovernmentCall(
                department=dept.name,
                subdepartment=sub,
                reason=_call_reason(dept.name, sub, frame, goal),
                required=dept.name in {"interior", "defense"} and scores.get(dept.name, 0.0) >= 0.55,
                executor_roles=dept.executor_roles,
            ))
    for request in latent_requests or []:
        for subdepartment in request.get("suggested_subdepartments") or []:
            department_name = _department_for_subdepartment(str(subdepartment))
            if not department_name:
                continue
            dept = CABINET_DEPARTMENTS[department_name]
            calls.append(GovernmentCall(
                department=dept.name,
                subdepartment=str(subdepartment),
                reason=f"latent request from {request.get('sender')}: {request.get('reason', '')}",
                required=_num(request, "severity") >= 0.65,
                executor_roles=dept.executor_roles,
            ))
    return _dedupe_calls(calls)


def _subdepartments_for_department(department: str,
                                   frame: Mapping[str, Any],
                                   goal: Mapping[str, Any]) -> Tuple[str, ...]:
    dept = CABINET_DEPARTMENTS[department]
    pressures = frame.get("pressures") or {}
    if department == "interior":
        return (
            "settlement_planner",
            "cartographer_logistics",
            "territory_manager",
            "city_health_monitor",
            "mechanics_tutor",
            "strategy_tutor",
            "public_mood",
            "city_plan",
        )
    if department == "defense":
        return ("threat_map", "intelligence_director", "defense_planner", "diplomacy_review")
    if department == "science":
        return ("research_planner", "strategy_tutor", "historian_archivist")
    if department == "treasury":
        return ("economy_planner", "public_mood", "interaction_budget", "verification_auditor")
    if department == "foreign_affairs":
        return (
            ("threat_map", "intelligence_director", "diplomacy_review", "defense_planner")
            if _num(pressures, "defense") > 0.25
            else ("threat_map", "intelligence_director", "diplomacy_review")
        )
    if department == "operations":
        return (
            "interaction_budget",
            "ambition_broker",
            "succession_council",
            "verification_auditor",
            "mcts_rollout_planner",
            "war_games_council",
            "historian_archivist",
            "training_director",
        )
    return dept.subdepartments


def _call_reason(department: str,
                 subdepartment: str,
                 frame: Mapping[str, Any],
                 goal: Mapping[str, Any]) -> str:
    phase = frame.get("phase", "unknown")
    pressures = frame.get("pressures") or {}
    if subdepartment == "settlement_planner":
        return f"{department} needs expansion tempo in phase={phase}"
    if subdepartment == "cartographer_logistics":
        return "interior needs map, route, settler, and worker logistics before issuing executor pressure"
    if subdepartment == "territory_manager":
        return "interior splits concrete territory work orders for settlers, workers, roads, and scouting"
    if subdepartment == "city_health_monitor":
        return "interior checks city population, food, unrest, and disease pressure before city production"
    if subdepartment == "defense_planner":
        return f"{department} must price defense pressure={_num(pressures, 'defense'):.2f}"
    if subdepartment == "intelligence_director":
        return "foreign affairs needs rival beliefs, uncertainty, and likely intent before negotiation"
    if subdepartment == "research_planner":
        return f"{department} aligns tech pressure={_num(goal, 'tech'):.2f}"
    if subdepartment == "economy_planner":
        return "treasury aligns tax/science posture with doctrine"
    if subdepartment == "interaction_budget":
        return "operations controls LLM/tool-call budget"
    if subdepartment == "verification_auditor":
        return "operations verifies that source mix and outcomes match the plan"
    if subdepartment == "mcts_rollout_planner":
        return "operations runs bounded abstract rollouts to rank future-state agendas"
    if subdepartment == "war_games_council":
        return "operations runs cheap abstract agenda forecasts before committing the cabinet"
    if subdepartment == "historian_archivist":
        return "parent asks history to compress durable lessons for small LLM context"
    if subdepartment == "training_director":
        return "operations maps trace evidence to tensor and delegation training priorities"
    if subdepartment == "public_mood":
        return "cabinet checks domestic consent and legitimacy pressure"
    if subdepartment == "ambition_broker":
        return "operations tracks faction ambition so divergence stays intentional"
    if subdepartment == "succession_council":
        return "operations preserves institutional continuity across office turnover"
    if subdepartment == "strategy_tutor":
        return "parent requests long-horizon gameplay doctrine questions"
    if subdepartment == "city_plan":
        return "interior converts national goals into city production focus"
    if subdepartment == "mechanics_tutor":
        return "interior requests high-level Freeciv mechanic hints without selecting actions"
    if subdepartment == "diplomacy_review":
        return "foreign affairs asks reviewers to classify treaty risk before env action"
    if subdepartment == "threat_map":
        return "foreign affairs and defense need relation/front evidence"
    return f"{department} requested {subdepartment}"


def _agenda_from_scores(scores: Mapping[str, float]) -> str:
    return max(scores, key=lambda key: scores[key])


def _agenda_from_council(council: Mapping[str, Any]) -> str:
    domain = str(council.get("agenda_domain") or "")
    return {
        "expansion": "interior",
        "war": "defense",
        "science": "science",
        "diplomacy": "foreign_affairs",
        "economy": "treasury",
        "domestic": "interior",
    }.get(domain, "")


def _doctrine_from_goal(goal: Mapping[str, Any]) -> str:
    weights = {
        "expansion": _num(goal, "expansion"),
        "military": _num(goal, "military"),
        "tech": _num(goal, "tech"),
        "diplomacy": _num(goal, "diplomacy"),
    }
    return max(weights, key=lambda key: weights[key])


def _doctrine_from_council(council: Mapping[str, Any]) -> str:
    return str(council.get("doctrine") or "")


def _reasoning(frame: Mapping[str, Any],
               goal: Mapping[str, Any],
               agenda: str,
               calls: List[GovernmentCall]) -> str:
    departments = ", ".join(_dedupe([call.department for call in calls]))
    return (
        f"phase={frame.get('phase')} agenda={agenda}; "
        f"goal(exp={_num(goal, 'expansion'):.2f}, mil={_num(goal, 'military'):.2f}, "
        f"tech={_num(goal, 'tech'):.2f}, dip={_num(goal, 'diplomacy'):.2f}); "
        f"leader calls departments={departments}"
    )


def _dedupe_calls(calls: List[GovernmentCall]) -> List[GovernmentCall]:
    seen = set()
    out: List[GovernmentCall] = []
    for call in calls:
        key = call.subdepartment
        if key in seen:
            continue
        seen.add(key)
        out.append(call)
    return out


def _dedupe(values: List[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        if value not in out:
            out.append(value)
    return out


def _department_for_subdepartment(subdepartment: str) -> str:
    for name, department in CABINET_DEPARTMENTS.items():
        if subdepartment in department.subdepartments:
            return name
    return ""


def _num(values: Mapping[str, Any], key: str) -> float:
    try:
        return float(values.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def _council_decision(blackboard: Any) -> Dict[str, Any]:
    directive = getattr(blackboard, "strategy_directive", {}) or {}
    council = directive.get("council_decision") if isinstance(directive, Mapping) else {}
    return dict(council) if isinstance(council, Mapping) else {}


def _council_department_boosts(council: Mapping[str, Any]) -> Dict[str, float]:
    if not council:
        return {}
    boosts: Dict[str, float] = {}
    domain = str(council.get("agenda_domain") or "")
    doctrine = str(council.get("doctrine") or "")
    domain_departments = {
        "expansion": ("interior",),
        "war": ("defense", "foreign_affairs"),
        "science": ("science",),
        "diplomacy": ("foreign_affairs", "defense"),
        "economy": ("treasury",),
        "domestic": ("interior", "treasury"),
    }
    doctrine_departments = {
        "expansion": ("interior",),
        "military": ("defense",),
        "diplomacy": ("foreign_affairs",),
        "science": ("science",),
        "economy": ("treasury",),
        "domestic": ("interior",),
    }
    for department in domain_departments.get(domain, ()):
        boosts[department] = boosts.get(department, 0.0) + 0.35
    for department in doctrine_departments.get(doctrine, ()):
        boosts[department] = boosts.get(department, 0.0) + 0.30
    for handoff in council.get("executor_handoffs") or ():
        if not isinstance(handoff, Mapping):
            continue
        for department in _departments_for_role(str(handoff.get("recipient") or "")):
            boosts[department] = boosts.get(department, 0.0) + 0.12
    return boosts


def _departments_for_role(role: str) -> Tuple[str, ...]:
    return {
        "engineer": ("interior",),
        "governor": ("interior", "defense", "science", "treasury"),
        "military": ("defense", "foreign_affairs"),
        "diplomat": ("foreign_affairs",),
        "science": ("science",),
        "economy": ("treasury",),
    }.get(role, ())
