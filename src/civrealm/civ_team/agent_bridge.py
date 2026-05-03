"""Bridges shared LLM/advisor state into tensor-policy calls."""
from __future__ import annotations

from typing import Any, Dict, Iterable

from civrealm.civ_team.strategy.task_board import tasks_for_role


def tensor_context_digest(ctx: Any,
                          role_name: str,
                          actor_id: Any,
                          legal: Iterable[str],
                          extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    city_plan = (ctx.blackboard.city_plans or {}).get(actor_id)
    legal_actions = list(legal or [])
    digest = {
        "role": role_name,
        "actor_id": actor_id,
        "legal_count": len(legal_actions),
        "legal_actions": legal_actions[:32],
        "goals": ctx.blackboard.goals.as_dict(),
        "fronts": dict(ctx.blackboard.fronts or {}),
        "city_plan": city_plan,
        "strategic_flags": dict(ctx.blackboard.strategic_flags or {}),
        "logistics_plan": dict(getattr(ctx.blackboard, "logistics_plan", {}) or {}),
        "city_health_plan": dict(getattr(ctx.blackboard, "city_health_plan", {}) or {}),
        "territory_plan": dict(getattr(ctx.blackboard, "territory_plan", {}) or {}),
        "opponent_beliefs": dict(getattr(ctx.blackboard, "opponent_beliefs", {}) or {}),
        "verification_audit": dict(getattr(ctx.blackboard, "verification_audit", {}) or {}),
        "rollout_plan": dict(getattr(ctx.blackboard, "rollout_plan", {}) or {}),
        "wargame_forecasts": dict(getattr(ctx.blackboard, "wargame_forecasts", {}) or {}),
        "historical_doctrine": dict(getattr(ctx.blackboard, "historical_doctrine", {}) or {}),
        "training_priorities": dict(getattr(ctx.blackboard, "training_priorities", {}) or {}),
        "tensor_tasks": tasks_for_role(ctx.blackboard, role_name)[:5],
        "memory_namespaces": sorted(ctx.blackboard.memory.namespace_owners.keys()),
    }
    if extra:
        digest.update(dict(extra))
    return digest


def record_tensor_context(ctx: Any,
                          role_name: str,
                          actor_id: Any,
                          legal: Iterable[str],
                          extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    digest = tensor_context_digest(ctx, role_name, actor_id, legal, extra)
    ctx.blackboard.bump(f"bridge.tensor_context.{role_name}")
    ctx.blackboard.write_memory(
        namespace="tensor_bridge",
        key=f"{role_name}:{actor_id}",
        value=digest,
        writer=role_name,
        tags=["tensor", role_name, "llm_to_tensor"],
        allow_cross_writer=True,
    )
    return digest
