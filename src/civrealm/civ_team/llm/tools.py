"""Read-only local tools for LLM swarm agents."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List

from civrealm.civ_team.foreign_relations import relation_summary
from civrealm.civ_team.runtime.domain_model.state_summary import count_entities
from civrealm.civ_team.strategy.early_game import early_game_context
from civrealm.civ_team.strategy.decision_context import build_decision_context
from civrealm.civ_team.strategy.emergent import emergent_strategy_context
from civrealm.civ_team.strategy.environment_explainer import explain_environment
from civrealm.civ_team.government.context_splitter import context_for_recipient
from civrealm.civ_team.architecture.persona import persona_for_agent
from civrealm.civ_team.knowledge.freeciv_manual import compact_manual_card


ToolFn = Callable[[Any], Dict[str, Any]]


def available_tool_names() -> List[str]:
    return sorted(TOOL_REGISTRY)


def run_tool(ctx: Any, name: str) -> Dict[str, Any]:
    fn = TOOL_REGISTRY[name]
    result = fn(ctx)
    ctx.blackboard.bump(f"swarm.tool.{name}")
    ctx.blackboard.write_memory(
        namespace="swarm_tools",
        key=f"{name}:{ctx.blackboard.turn}",
        value=_compact(result),
        writer="swarm",
        tags=["tool", name],
        allow_cross_writer=True,
    )
    return result


def tool_state_summary(ctx: Any) -> Dict[str, Any]:
    info = ctx.info or {}
    obs = ctx.observation
    return {
        "turn": info.get("turn", ctx.blackboard.turn),
        "own_cities": count_entities(info, obs, "city"),
        "own_units": count_entities(info, obs, "unit"),
        "visible_foreign_players": count_entities(info, obs, "others_player"),
        "visible_enemy_units": count_entities(info, obs, "others_unit"),
        "visible_enemy_cities": count_entities(info, obs, "others_city"),
    }


def tool_goal_vector(ctx: Any) -> Dict[str, Any]:
    return ctx.blackboard.goals.as_dict()


def tool_foreign_relations(ctx: Any) -> Dict[str, Any]:
    return {
        "summary": relation_summary(ctx.blackboard.foreign_relations),
        "records": ctx.blackboard.foreign_relations_as_dict(),
    }


def tool_fronts(ctx: Any) -> Dict[str, Any]:
    return dict(ctx.blackboard.fronts or {})


def tool_border_pressure(ctx: Any) -> Dict[str, Any]:
    return {
        "fronts": dict(ctx.blackboard.fronts or {}),
        "opponent_beliefs": dict(getattr(ctx.blackboard, "opponent_beliefs", {}) or {}),
        "visible_enemy_units": count_entities(ctx.info or {}, ctx.observation, "others_unit"),
        "visible_enemy_cities": count_entities(ctx.info or {}, ctx.observation, "others_city"),
    }


def tool_cities_at_risk(ctx: Any) -> Dict[str, Any]:
    health = dict(getattr(ctx.blackboard, "city_health_plan", {}) or {})
    fronts = dict(ctx.blackboard.fronts or {})
    risk_rows = []
    for row in health.get("cities", []) or health.get("city_rows", []) or []:
        if isinstance(row, dict) and (
            row.get("risk") or row.get("threat") or row.get("food_pressure")
        ):
            risk_rows.append(row)
    return {
        "max_threat": fronts.get("max_threat", 0.0),
        "defense_posture": fronts.get("defense_posture", "unknown"),
        "city_health_summary": health.get("summary", ""),
        "risk_count": len(risk_rows),
        "cities": risk_rows[:8],
    }


def tool_city_plans(ctx: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (ctx.blackboard.city_plans or {}).items()}


def tool_strategic_flags(ctx: Any) -> Dict[str, Any]:
    return dict(ctx.blackboard.strategic_flags or {})


def tool_logistics_plan(ctx: Any) -> Dict[str, Any]:
    return dict(getattr(ctx.blackboard, "logistics_plan", {}) or {})


def tool_city_health_plan(ctx: Any) -> Dict[str, Any]:
    return dict(getattr(ctx.blackboard, "city_health_plan", {}) or {})


def tool_territory_plan(ctx: Any) -> Dict[str, Any]:
    return dict(getattr(ctx.blackboard, "territory_plan", {}) or {})


def tool_opponent_beliefs(ctx: Any) -> Dict[str, Any]:
    return dict(getattr(ctx.blackboard, "opponent_beliefs", {}) or {})


def tool_verification_audit(ctx: Any) -> Dict[str, Any]:
    return dict(getattr(ctx.blackboard, "verification_audit", {}) or {})


def tool_rollout_plan(ctx: Any) -> Dict[str, Any]:
    return dict(getattr(ctx.blackboard, "rollout_plan", {}) or {})


def tool_wargame_forecasts(ctx: Any) -> Dict[str, Any]:
    return dict(getattr(ctx.blackboard, "wargame_forecasts", {}) or {})


def tool_historical_doctrine(ctx: Any) -> Dict[str, Any]:
    return dict(getattr(ctx.blackboard, "historical_doctrine", {}) or {})


def tool_world_delta(ctx: Any) -> Dict[str, Any]:
    return dict(getattr(ctx.blackboard, "world_delta", {}) or {})


def tool_doctrine_journal(ctx: Any) -> Dict[str, Any]:
    journal = dict(getattr(ctx.blackboard, "doctrine_journal", {}) or {})
    journal["entries"] = list(journal.get("entries") or [])[-6:]
    return journal


def tool_plan_ledger(ctx: Any) -> Dict[str, Any]:
    ledger = dict(getattr(ctx.blackboard, "plan_ledger", {}) or {})
    ledger["milestones"] = list(ledger.get("milestones") or [])[-8:]
    return ledger


def tool_training_priorities(ctx: Any) -> Dict[str, Any]:
    return dict(getattr(ctx.blackboard, "training_priorities", {}) or {})


def tool_subagent_reports(ctx: Any) -> Dict[str, Any]:
    return {
        name: {
            "turn": record.get("turn"),
            "caller": record.get("caller"),
            "purpose": record.get("purpose"),
            "report": record.get("report"),
        }
        for name, record in (ctx.blackboard.subagent_reports or {}).items()
        if isinstance(record, dict)
    }


def tool_recent_events(ctx: Any) -> Dict[str, Any]:
    return {"events": list(ctx.blackboard.recent_events[-8:])}


def tool_agent_memory(ctx: Any) -> Dict[str, Any]:
    agent_name = str(getattr(ctx, "active_swarm_agent", "strategist"))
    scoped = context_for_recipient(ctx.blackboard, agent_name)
    if hasattr(ctx.blackboard, "query_memory_for_agent"):
        cues = ctx.blackboard.query_memory_for_agent(
            agent_name,
            departments=list(scoped.get("departments") or []),
            subdepartments=list(scoped.get("subdepartments") or []),
            purpose=str(scoped.get("purpose") or ""),
            tags=["swarm", "council", "strategy", agent_name],
            limit=6,
        )
        return {
            "mode": "scoped_relevance",
            "agent": agent_name,
            "cue_count": len(cues),
            "cues": cues,
            "excluded": {
                "full_memory_snapshot": True,
            },
        }
    return ctx.blackboard.memory_snapshot(limit=10)


def tool_early_game_plan(ctx: Any) -> Dict[str, Any]:
    return early_game_context(ctx.info or {}, ctx.observation, ctx.blackboard)


def tool_environment_frame(ctx: Any) -> Dict[str, Any]:
    return explain_environment(ctx.info or {}, ctx.observation, ctx.blackboard)


def tool_strategy_directive(ctx: Any) -> Dict[str, Any]:
    return emergent_strategy_context(ctx.info or {}, ctx.observation, ctx.blackboard)


def tool_decision_context(ctx: Any) -> Dict[str, Any]:
    agent_name = getattr(ctx, "active_swarm_agent", "strategist")
    return build_decision_context(ctx, str(agent_name))


def tool_government_plan(ctx: Any) -> Dict[str, Any]:
    plan = dict(getattr(ctx.blackboard, "government_plan", {}) or {})
    return {
        key: value
        for key, value in plan.items()
        if key != "context_slices"
    }


def tool_government_context(ctx: Any) -> Dict[str, Any]:
    agent_name = getattr(ctx, "active_swarm_agent", "strategist")
    context = context_for_recipient(ctx.blackboard, str(agent_name))
    return context or {
        "recipient": str(agent_name),
        "available_context_keys": sorted(
            (getattr(ctx.blackboard, "government_contexts", {}) or {}).keys()
        ),
    }


def tool_tensor_task_board(ctx: Any) -> Dict[str, Any]:
    agent_name = str(getattr(ctx, "active_swarm_agent", "strategist"))
    board = dict(getattr(ctx.blackboard, "tensor_task_board", {}) or {})
    if agent_name == "strategist":
        tasks = list(board.get("tasks") or [])
    else:
        tasks = [
            task for task in board.get("tasks", [])
            if str(task.get("role")) == agent_name
            or str(task.get("tensor_agent")) == agent_name
        ]
    return {
        "kind": board.get("kind", "civteam.tensor_task_board.v1"),
        "turn": board.get("turn"),
        "agenda": board.get("agenda"),
        "doctrine": board.get("doctrine"),
        "visible_task_count": len(tasks),
        "tasks": tasks[:8],
        "excluded": {"unrelated_tensor_tasks": agent_name != "strategist"},
    }


def tool_agent_state(ctx: Any) -> Dict[str, Any]:
    agent_name = getattr(ctx, "active_swarm_agent", "strategist")
    return ctx.blackboard.agent_states.get(str(agent_name))


def tool_office_persona(ctx: Any) -> Dict[str, Any]:
    agent_name = getattr(ctx, "active_swarm_agent", "strategist")
    return persona_for_agent(ctx.blackboard, str(agent_name))


def tool_freeciv_manual(ctx: Any) -> Dict[str, Any]:
    agent_name = getattr(ctx, "active_swarm_agent", "strategist")
    return compact_manual_card(str(agent_name))


TOOL_REGISTRY: Dict[str, ToolFn] = {
    "state_summary": tool_state_summary,
    "goal_vector": tool_goal_vector,
    "foreign_relations": tool_foreign_relations,
    "fronts": tool_fronts,
    "border_pressure": tool_border_pressure,
    "cities_at_risk": tool_cities_at_risk,
    "city_plans": tool_city_plans,
    "strategic_flags": tool_strategic_flags,
    "logistics_plan": tool_logistics_plan,
    "city_health_plan": tool_city_health_plan,
    "territory_plan": tool_territory_plan,
    "opponent_beliefs": tool_opponent_beliefs,
    "verification_audit": tool_verification_audit,
    "rollout_plan": tool_rollout_plan,
    "wargame_forecasts": tool_wargame_forecasts,
    "historical_doctrine": tool_historical_doctrine,
    "world_delta": tool_world_delta,
    "doctrine_journal": tool_doctrine_journal,
    "plan_ledger": tool_plan_ledger,
    "training_priorities": tool_training_priorities,
    "subagent_reports": tool_subagent_reports,
    "recent_events": tool_recent_events,
    "agent_memory": tool_agent_memory,
    "early_game_plan": tool_early_game_plan,
    "environment_frame": tool_environment_frame,
    "strategy_directive": tool_strategy_directive,
    "decision_context": tool_decision_context,
    "government_plan": tool_government_plan,
    "government_context": tool_government_context,
    "tensor_task_board": tool_tensor_task_board,
    "agent_state": tool_agent_state,
    "office_persona": tool_office_persona,
    "freeciv_manual": tool_freeciv_manual,
}


def _compact(value: Any, max_text: int = 500) -> Any:
    text = str(value)
    if len(text) <= max_text:
        return value
    return {"summary": text[:max_text] + "..."}
