"""Decision-context synthesis for LLM brains and tensor handoffs.

This module is deliberately not an LLM prompt template. It is a typed, grounded
state compression layer: each large agent can read it, decide which subagents to
call, and hand clear directives to tensor executors without touching Freeciv
actions directly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping

from civrealm.civ_team.architecture.information_flow import InformationSignal
from civrealm.civ_team.strategy.environment_explainer import build_environment_frame
from civrealm.civ_team.strategy.task_board import tasks_for_role


@dataclass(frozen=True)
class DecisionContext:
    turn: int
    agent: str
    thesis: str
    horizon: Dict[str, str]
    call_plan: List[Dict[str, Any]]
    tensor_routing: Dict[str, Dict[str, Any]]
    tensor_task_board: List[Dict[str, Any]]
    memory_cues: List[Dict[str, Any]]
    checks: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_decision_context(ctx: Any, agent_name: str = "strategist") -> Dict[str, Any]:
    """Build and publish the shared reasoning frame for one LLM agent."""
    bb = ctx.blackboard
    frame = build_environment_frame(ctx.info or {}, ctx.observation, bb).to_dict()
    goal = bb.goals.as_dict()
    memory_cues = _memory_cues(bb, agent_name)
    call_plan = _call_plan(agent_name, frame, goal)
    routing = _tensor_routing(frame, goal)
    task_board = _visible_tasks(bb, agent_name)
    thesis = _thesis(agent_name, frame, goal, memory_cues)
    checks = _checks(frame, goal, routing)
    out = DecisionContext(
        turn=int(frame.get("turn", getattr(bb, "turn", 0)) or 0),
        agent=agent_name,
        thesis=thesis,
        horizon={
            "now": _now_horizon(frame),
            "next_5_turns": _near_horizon(frame, goal),
            "long_term": _long_horizon(goal, memory_cues),
        },
        call_plan=call_plan,
        tensor_routing=routing,
        tensor_task_board=task_board,
        memory_cues=memory_cues,
        checks=checks,
    ).to_dict()
    bb.write_memory(
        namespace="decision_context",
        key=f"{agent_name}:{out['turn']}",
        value=out,
        writer="decision_context",
        tags=["decision_context", agent_name],
        allow_cross_writer=True,
    )
    bb.publish_signal(InformationSignal(
        "brain.decision_context",
        "decision_context",
        out["turn"],
        out,
        provenance=("strategy.decision_context",),
        tags=("decision_context", agent_name),
    ))
    return out


def _thesis(agent_name: str,
            frame: Mapping[str, Any],
            goal: Mapping[str, Any],
            memory_cues: List[Dict[str, Any]]) -> str:
    phase = frame.get("phase", "unknown")
    facts = frame.get("facts") or {}
    pressures = frame.get("pressures") or {}
    if pressures.get("defense", 0.0) >= 0.55:
        priority = "survive immediate pressure before expanding"
    elif pressures.get("expansion", 0.0) >= 0.35:
        priority = "convert expansion intent into cities, settlers, workers, and roads"
    elif pressures.get("science", 0.0) >= 0.55:
        priority = "compound city value through science and economy"
    else:
        priority = "preserve tempo while waiting for a stronger opportunity"
    memory_note = "memory is sparse"
    if memory_cues:
        memory_note = f"recent memory cue: {memory_cues[0].get('summary', '')}"
    return (
        f"{agent_name} sees phase={phase}, cities={facts.get('cities')}, "
        f"units={facts.get('units')}; priority is to {priority}; {memory_note}."
    )


def _call_plan(agent_name: str,
               frame: Mapping[str, Any],
               goal: Mapping[str, Any]) -> List[Dict[str, Any]]:
    focus = list(frame.get("agent_focus") or [])
    pressures = frame.get("pressures") or {}
    plan: List[Dict[str, Any]] = []

    def add(name: str, reason: str, required: bool = False) -> None:
        if not any(row["agent"] == name for row in plan):
            plan.append({"agent": name, "reason": reason, "required": required})

    if agent_name == "strategist":
        if "settlement_planner" in focus or goal.get("expansion", 0.0) >= 0.35:
            add("settlement_planner", "settlement tempo controls early snowball", True)
        if pressures.get("defense", 0.0) >= 0.35:
            add("defense_planner", "threat can invalidate expansion plans", True)
        if goal.get("tech", 0.0) >= 0.20:
            add("research_planner", "science must support current doctrine")
        add("economy_planner", "budget and production rates bound long-term plans")
    elif agent_name == "diplomat":
        add("defense_planner", "treaty choices depend on threat and deterrence", True)
    elif agent_name == "science":
        add("research_planner", "legal tech choice must match doctrine", True)
        add("economy_planner", "science rate and city economy determine payoff")
    return plan


def _tensor_routing(frame: Mapping[str, Any],
                    goal: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    directives = frame.get("tensor_directives") or {}
    pressures = frame.get("pressures") or {}
    routing: Dict[str, Dict[str, Any]] = {}
    for role, role_directives in directives.items():
        categories = _expected_categories(str(role), list(role_directives), pressures, goal)
        routing[str(role)] = {
            "directives": list(role_directives),
            "expected_action_categories": categories,
            "source": "tensor_policy",
            "fallback_allowed": "only if no model proposal is legal",
        }
    return routing


def _visible_tasks(bb: Any, agent_name: str) -> List[Dict[str, Any]]:
    if agent_name == "strategist":
        board = getattr(bb, "tensor_task_board", {}) or {}
        return [dict(task) for task in list(board.get("tasks") or [])[:8]]
    return tasks_for_role(bb, agent_name)[:8]


def _expected_categories(role: str,
                         directives: List[str],
                         pressures: Mapping[str, float],
                         goal: Mapping[str, Any]) -> List[str]:
    text = " ".join(directives)
    categories: List[str] = []
    if role == "engineer":
        if "found_city_if_legal" in text:
            categories.append("settlement")
        if any(k in text for k in ("connect_cities", "improve_best_tile")):
            categories.append("infrastructure")
        if "scout" in text:
            categories.append("exploration")
    if role == "governor":
        if any(k in text for k in ("prefer_settlers", "prefer_workers", "preserve_growth")):
            categories.append("city_growth")
        if any(k in text for k in ("prefer_defenders", "prefer_barracks_or_walls")):
            categories.append("city_military")
        if goal.get("tech", 0.0) >= 0.25:
            categories.append("city_economy")
    if role == "military" or pressures.get("defense", 0.0) >= 0.45:
        categories.append("defense")
    return _dedupe(categories or ["other"])


def _memory_cues(bb: Any, agent_name: str) -> List[Dict[str, Any]]:
    records = bb.memory.query(limit=10)
    cues: List[Dict[str, Any]] = []
    for record in records:
        if not _memory_relevant(record, agent_name):
            continue
        value = record.value
        cues.append({
            "namespace": record.namespace,
            "turn": record.turn,
            "tags": list(record.tags),
            "summary": _summarize_value(value),
        })
        if len(cues) >= 4:
            break
    return cues


def _memory_relevant(record: Any, agent_name: str) -> bool:
    tags = set(record.tags)
    if agent_name in tags:
        return True
    return bool(tags.intersection({
        "goal",
        "council",
        "early_game",
        "strategy",
        "subagent",
        "environment",
        "llm",
    }))


def _checks(frame: Mapping[str, Any],
            goal: Mapping[str, Any],
            routing: Mapping[str, Any]) -> List[str]:
    checks = [
        "every env action must be selected from legal_actions",
        "tensor roles execute actions; LLM roles set goals or exact legal diplomacy/science only",
    ]
    if frame.get("affordances", {}).get("can_found_city"):
        checks.append("if build_city is legal under expansion pressure, engineer should strongly prefer it")
    if goal.get("expansion", 0.0) >= 0.35 and "governor" in routing:
        checks.append("governor should avoid coinage and prefer settler/worker/growth queues")
    return checks


def _now_horizon(frame: Mapping[str, Any]) -> str:
    opps = frame.get("opportunities") or []
    risks = frame.get("risks") or []
    return f"act on {opps[:2]} while guarding {risks[:2]}"


def _near_horizon(frame: Mapping[str, Any], goal: Mapping[str, Any]) -> str:
    if goal.get("expansion", 0.0) >= 0.35:
        return "increase city count and connect/improve core tiles"
    if frame.get("pressures", {}).get("defense", 0.0) >= 0.45:
        return "stabilize military posture and avoid exposed settlers"
    return "turn current cities into stronger production and research"


def _long_horizon(goal: Mapping[str, Any], memory_cues: List[Dict[str, Any]]) -> str:
    if memory_cues:
        return "adapt doctrine using accumulated memory while preserving identity"
    if goal.get("tech", 0.0) >= 0.30:
        return "compound into science/economy advantage"
    return "snowball early tempo into a durable civilization"


def _summarize_value(value: Any) -> str:
    if isinstance(value, dict):
        for key in ("summary", "notes", "reason", "narrative"):
            if value.get(key):
                return str(value[key])[:180]
        keys = ", ".join(str(k) for k in list(value)[:5])
        return f"dict keys: {keys}"
    return str(value)[:180]


def _dedupe(values: List[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out
