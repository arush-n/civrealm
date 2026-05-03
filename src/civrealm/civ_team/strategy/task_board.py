"""Future-oriented task board connecting LLM plans to tensor executors.

The task board is not an action script. It converts government doctrine,
environment affordances, and memory cues into scoped objectives that focused
tensor agents can read while still ranking only legal Freeciv actions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

from pydantic import BaseModel, ConfigDict, Field

from civrealm.civ_team.strategy.environment_explainer import build_environment_frame


class TensorTask(BaseModel):
    """One future-oriented responsibility for a focused tensor executor."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    role: str
    tensor_agent: str
    horizon: str
    priority: float
    objective: str
    directive: str
    expected_action_categories: List[str] = Field(default_factory=list)
    evidence: Dict[str, Any] = Field(default_factory=dict)


class TensorTaskBoard(BaseModel):
    """Serializable planning artifact shared by LLM brains and tensor hands."""

    model_config = ConfigDict(extra="forbid")

    kind: str = "civteam.tensor_task_board.v1"
    turn: int
    doctrine: str
    agenda: str
    tasks: List[TensorTask] = Field(default_factory=list)


def build_tensor_task_board(ctx: Any,
                            government_plan: Mapping[str, Any] | None = None
                            ) -> Dict[str, Any]:
    """Build, publish, and return tensor executor tasks for this decision surface."""

    bb = ctx.blackboard
    frame = build_environment_frame(ctx.info or {}, ctx.observation, bb).to_dict()
    plan = dict(government_plan or getattr(bb, "government_plan", {}) or {})
    goal = bb.goals.as_dict()
    tasks = _tasks(frame, goal, plan, bb)
    board = TensorTaskBoard(
        turn=int(frame.get("turn", getattr(bb, "turn", 0)) or 0),
        doctrine=str(plan.get("doctrine") or _dominant_goal(goal)),
        agenda=str(plan.get("agenda") or "operations"),
        tasks=tasks,
    ).model_dump(mode="json")
    if hasattr(bb, "set_shared_state"):
        bb.set_shared_state("tensor_task_board", board, "task_board")
    bb.write_memory(
        namespace="tensor_task_board",
        key=f"turn:{board['turn']}",
        value=board,
        writer="task_board",
        tags=["task_board", board["agenda"], board["doctrine"], "llm_to_tensor"],
        allow_cross_writer=True,
    )
    bb.record_coordination(
        "tensor_task_board",
        {
            "task_count": len(board["tasks"]),
            "agents": sorted({task["tensor_agent"] for task in board["tasks"]}),
        },
    )
    for task in board["tasks"]:
        bb.bump(f"tensor_task.{task['tensor_agent']}")
    return board


def tasks_for_tensor_agent(blackboard: Any, tensor_agent: str) -> List[Dict[str, Any]]:
    """Read task-board entries for a focused tensor executor."""

    board = getattr(blackboard, "tensor_task_board", {}) or {}
    return [
        dict(task)
        for task in board.get("tasks", [])
        if str(task.get("tensor_agent")) == str(tensor_agent)
    ]


def tasks_for_role(blackboard: Any, role: str) -> List[Dict[str, Any]]:
    """Read task-board entries for a broad stable executor role."""

    board = getattr(blackboard, "tensor_task_board", {}) or {}
    return [
        dict(task)
        for task in board.get("tasks", [])
        if str(task.get("role")) == str(role)
    ]


def _tasks(frame: Mapping[str, Any],
           goal: Mapping[str, Any],
           plan: Mapping[str, Any],
           blackboard: Any) -> List[TensorTask]:
    pressures = frame.get("pressures") or {}
    affordances = frame.get("affordances") or {}
    phase = str(frame.get("phase") or "unknown")
    logistics = dict(getattr(blackboard, "logistics_plan", {}) or {})
    city_health = dict(getattr(blackboard, "city_health_plan", {}) or {})
    territory = dict(getattr(blackboard, "territory_plan", {}) or {})
    opponent_beliefs = dict(getattr(blackboard, "opponent_beliefs", {}) or {})
    verification = dict(getattr(blackboard, "verification_audit", {}) or {})
    rollout_plan = dict(getattr(blackboard, "rollout_plan", {}) or {})
    forecasts = dict(getattr(blackboard, "wargame_forecasts", {}) or {})
    doctrine_boost = _forecast_boost(forecasts)
    rollout_boost = _rollout_boost(rollout_plan)
    health_pressure = _city_health_pressure(city_health)
    queued_settler = (
        city_health.get("queued_settler")
        if isinstance(city_health.get("queued_settler"), Mapping)
        else {}
    )
    queued_settler_pressure = _queued_settler_pressure(queued_settler)
    expansion_pressure = max(
        _num(goal, "expansion"),
        _num(pressures, "expansion"),
        _logistics_expansion_pressure(logistics),
        _territory_expansion_pressure(territory),
        queued_settler_pressure,
        rollout_boost.get("expand", 0.0),
        rollout_boost.get("grow_city_output", 0.0),
        0.55 if verification.get("checks", {}).get("growth_stalled") else 0.0,
    )
    defense_pressure = max(
        _num(goal, "military"),
        _num(pressures, "defense"),
        _belief_defense_pressure(opponent_beliefs),
        rollout_boost.get("defend", 0.0),
        0.55 if str(plan.get("agenda") or "") == "defense" else 0.0,
        0.55 if str(plan.get("doctrine") or "") == "military" else 0.0,
    )
    development_pressure = max(
        _num(pressures, "development"),
        0.55 if logistics.get("priority") == "connect_and_improve_core" else 0.0,
        _territory_development_pressure(territory),
        rollout_boost.get("improve_territory", 0.0),
    )
    science_pressure = max(
        _num(goal, "tech"),
        0.45 if doctrine_boost.get("science", 0.0) >= 0.65 else 0.0,
        rollout_boost.get("research", 0.0),
    )
    out: List[TensorTask] = []

    def add(agent: str, role: str, horizon: str, priority: float,
            objective: str, directive: str, categories: List[str]) -> None:
        cue_count = len(blackboard.query_memory_for_agent(
            agent,
            departments=[str(plan.get("agenda") or "")],
            purpose=objective,
            tags=["task_board", "strategy", role, agent],
            limit=3,
        )) if hasattr(blackboard, "query_memory_for_agent") else 0
        out.append(TensorTask(
            task_id=f"{int(frame.get('turn', 0))}:{agent}:{len(out)}",
            role=role,
            tensor_agent=agent,
            horizon=horizon,
            priority=round(max(0.0, min(1.0, priority)), 4),
            objective=objective,
            directive=directive,
            expected_action_categories=categories,
            evidence={
                "phase": phase,
                "agenda": plan.get("agenda"),
                "doctrine": plan.get("doctrine"),
                "memory_cue_count": cue_count,
                "logistics_priority": logistics.get("priority"),
                "city_health_status": city_health.get("status"),
                "city_growth_blocker_count": city_health.get("growth_blocker_count"),
                "queued_settler_active": queued_settler.get("active"),
                "queued_settler_city_id": queued_settler.get("city_id"),
                "queued_settler_age_turns": queued_settler.get("queue_age_turns"),
                "queued_settler_buy_ready": queued_settler.get("buy_ready"),
                "territory_posture": territory.get("posture"),
                "rollout_best_action": rollout_plan.get("best_action"),
                "opponent_primary_rival": opponent_beliefs.get("primary_rival"),
                "verification_status": verification.get("status"),
                "wargame_top_agenda": forecasts.get("top_agenda"),
            },
        ))

    if affordances.get("can_found_city") or expansion_pressure >= 0.35:
        add(
            "settlement_executor", "engineer", "now_to_5_turns",
            0.55 + 0.35 * expansion_pressure + doctrine_boost.get("expansion", 0.0),
            "increase city count without losing legal tempo",
            "found city if legal; otherwise move settlers toward viable frontier",
            ["settlement", "exploration"],
        )
        add(
            "city_growth_executor", "governor", "next_5_turns",
            0.50 + 0.30 * max(_num(goal, "expansion"), expansion_pressure)
            + 0.18 * queued_settler_pressure,
            "produce settlers/workers/growth that enable the next city",
            "prefer settlers, workers, and growth infrastructure over coinage",
            ["city_growth"],
        )
    if health_pressure >= 0.35:
        add(
            "city_growth_executor", "governor", "now_to_5_turns",
            0.48 + 0.35 * health_pressure,
            "resolve city health bottlenecks before they become growth or unrest failures",
            "treat city health report as pressure for sustainable production, not as a scripted build",
            ["city_health", "city_growth"],
        )
        add(
            "city_economy_executor", "governor", "next_10_turns",
            0.38 + 0.24 * health_pressure,
            "stabilize city food, happiness, sanitation, or trade if legal surfaces allow it",
            "prefer stabilizing economic or growth infrastructure when health risk is visible",
            ["city_health", "city_economy"],
        )
    if affordances.get("can_improve_land") or phase in {"expansion_race", "economic_compounding"} or development_pressure >= 0.50:
        add(
            "worker_infrastructure_executor", "engineer", "next_10_turns",
            0.45 + 0.25 * development_pressure,
            "turn new cities into productive connected territory",
            "connect cities and improve best legal worker tiles",
            ["infrastructure"],
        )
    if defense_pressure >= 0.35:
        add(
            "field_defense_executor", "military", "now_to_5_turns",
            0.45 + 0.45 * defense_pressure + doctrine_boost.get("defense", 0.0),
            "keep expansion survivable under threat",
            "screen cities and settlers; avoid suicidal attacks",
            ["defense"],
        )
        add(
            "city_defense_executor", "governor", "next_5_turns",
            0.40 + 0.35 * defense_pressure,
            "convert city production into deterrence when needed",
            "prefer defenders, barracks, or walls only under real threat",
            ["city_military"],
        )
    if science_pressure >= 0.25 or phase == "economic_compounding":
        add(
            "city_economy_executor", "governor", "next_10_turns",
            0.35 + 0.30 * science_pressure,
            "compound city economy and science after expansion basics",
            "prefer library, marketplace, granary when growth is stable",
            ["city_economy", "research"],
        )
    if rollout_boost.get("diplomacy", 0.0) >= 0.35 and defense_pressure >= 0.25:
        add(
            "field_defense_executor", "military", "now_to_5_turns",
            0.38 + 0.20 * defense_pressure,
            "hold military posture while diplomacy attempts to lower future threat",
            "avoid risky attacks while the government tests diplomacy/defense futures",
            ["defense", "diplomacy_support"],
        )
    if not out:
        add(
            "recon_executor", "engineer", "now_to_5_turns", 0.35,
            "preserve useful unit throughput while seeking better information",
            "scout safely and avoid idle units",
            ["exploration"],
        )
    return sorted(out, key=lambda task: task.priority, reverse=True)


def _dominant_goal(goal: Mapping[str, Any]) -> str:
    values = {
        "expansion": _num(goal, "expansion"),
        "military": _num(goal, "military"),
        "tech": _num(goal, "tech"),
        "diplomacy": _num(goal, "diplomacy"),
    }
    return max(values, key=lambda key: values[key])


def _num(values: Mapping[str, Any], key: str) -> float:
    try:
        return float(values.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def _logistics_expansion_pressure(logistics: Mapping[str, Any]) -> float:
    priority = str(logistics.get("priority") or "")
    if priority in {"settle_available_unit", "produce_or_route_settlers"}:
        return 0.75
    if priority == "scout_frontier":
        return 0.45
    return 0.0


def _belief_defense_pressure(opponent_beliefs: Mapping[str, Any]) -> float:
    beliefs = opponent_beliefs.get("beliefs") or []
    values: List[float] = []
    for belief in beliefs:
        if not isinstance(belief, Mapping):
            continue
        try:
            values.append(float(belief.get("threat", 0.0)))
        except (TypeError, ValueError):
            continue
    return max(values, default=0.0)


def _forecast_boost(forecasts: Mapping[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for row in forecasts.get("forecasts") or []:
        if not isinstance(row, Mapping):
            continue
        agenda = str(row.get("agenda") or "")
        try:
            score = float(row.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        if agenda:
            out[agenda] = max(0.0, min(0.12, score * 0.08))
    return out


def _rollout_boost(rollout_plan: Mapping[str, Any]) -> Dict[str, float]:
    rows = rollout_plan.get("forecasts") or []
    if not isinstance(rows, list) or not rows:
        return {}
    calibrated = bool(rollout_plan.get("calibrated_against_live_outcomes"))
    cap = 0.25 if calibrated else 0.10
    winner_bonus = 0.10 if calibrated else 0.04
    values: Dict[str, float] = {}
    best_value = None
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        action = str(row.get("action") or "")
        try:
            value = float(row.get("value", 0.0))
        except (TypeError, ValueError):
            value = 0.0
        if best_value is None:
            best_value = value
        if action:
            # Convert abstract future value into bounded pressure. Uncalibrated
            # forecasts are intentionally weak attention hints, not policy.
            values[action] = max(0.0, min(cap, value * 0.08))
    best_action = str(rollout_plan.get("best_action") or "")
    if best_action and best_action in values:
        values[best_action] = min(cap + winner_bonus, values[best_action] + winner_bonus)
    return values


def _city_health_pressure(city_health: Mapping[str, Any]) -> float:
    status = str(city_health.get("status") or "")
    try:
        risk = float(city_health.get("worst_risk", 0.0))
    except (TypeError, ValueError):
        risk = 0.0
    if status == "critical":
        return max(0.75, risk)
    if status == "watch":
        return max(0.40, risk)
    return max(0.0, min(0.30, risk))


def _queued_settler_pressure(queued_settler: Mapping[str, Any]) -> float:
    if not queued_settler.get("active"):
        return 0.0
    if queued_settler.get("buy_ready"):
        return 0.90
    if queued_settler.get("slow_queue"):
        return 0.82
    try:
        age = int(queued_settler.get("queue_age_turns") or 0)
    except (TypeError, ValueError):
        age = 0
    if age >= 8:
        return 0.70
    if age >= 4:
        return 0.55
    return 0.35


def _territory_expansion_pressure(territory: Mapping[str, Any]) -> float:
    posture = str(territory.get("posture") or "")
    if posture == "settle_frontier_now":
        return 0.82
    if posture == "create_settler_surface":
        return 0.68
    if posture == "scout_frontier":
        return 0.40
    return 0.0


def _territory_development_pressure(territory: Mapping[str, Any]) -> float:
    posture = str(territory.get("posture") or "")
    if posture == "connect_and_improve_core":
        return 0.72
    orders = territory.get("work_orders") or []
    values: List[float] = []
    for order in orders:
        if not isinstance(order, Mapping):
            continue
        if str(order.get("order") or "") in {"connect_city_network", "improve_food_and_growth_tiles", "improve_shield_tiles"}:
            try:
                values.append(float(order.get("priority", 0.0)))
            except (TypeError, ValueError):
                continue
    return max(values, default=0.0)
