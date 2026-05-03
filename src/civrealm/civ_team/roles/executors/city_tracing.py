"""Trace helpers for city executor proposals and safe non-actions."""
from __future__ import annotations

from typing import Any

from civrealm.civ_team.roles.executors.city_safety import (
    city_actor_context,
    city_safety_digest,
)


def city_metadata(ctx: Any, city_id: Any, legal: list[str],
                  safety: dict[str, Any], tensor_agent: Any) -> dict[str, Any]:
    """Build the common city-proposal metadata used by traces and training."""
    return {
        "city_id": city_id,
        "candidate_legal_actions": list(legal),
        "raw_legal_count": len(safety.get("raw_legal_actions") or []),
        "city_action_safety": city_safety_digest(safety),
        "actor_context": city_actor_context(ctx, city_id, safety),
        "growth_block_reason": safety.get("growth_block_reason"),
        **tensor_agent.metadata(),
    }


def record_queue_preservation(ctx: Any, city_id: Any,
                              safety: dict[str, Any]) -> None:
    """Record an intentional non-action when changing city output is unsafe."""
    digest = city_safety_digest(safety)
    record = {
        "role": "governor",
        "tensor_agent": "city_growth_executor",
        "city_id": city_id,
        "decision": "preserve_current_queue",
        "reason": _queue_preservation_reason(digest),
        "current_production": digest.get("current_production"),
        "remembered_production": digest.get("remembered_production"),
        "effective_production": digest.get("effective_production"),
        "city_size": digest.get("city_size"),
        "candidate_legal_actions": list(safety.get("candidate_legal_actions") or []),
        "blocked_actions": list(digest.get("blocked_actions") or []),
        "city_plan": (ctx.blackboard.city_plans or {}).get(city_id),
    }
    ctx.blackboard.bump("governor.safety_abstain.preserve_current_queue")
    ctx.blackboard.bump("tensor_agent.non_action.city_growth_executor")
    ctx.blackboard.record_coordination("governor_queue_preservation", record)
    ctx.blackboard.write_memory(
        namespace="governor_queue_preservation",
        key=f"turn:{ctx.blackboard.turn}:city:{city_id}",
        value=record,
        writer="governor",
        tags=["governor", "city_growth_executor", "queue_preservation"],
    )
    ctx.blackboard.log_event(
        f"governor preserved city:{city_id} queue "
        f"({record['reason']}; current={record['current_production']})"
    )


def _queue_preservation_reason(digest: dict[str, Any]) -> str:
    current = str(digest.get("current_production") or "").lower()
    if any(token in current for token in ("warrior", "phalanx", "legion")):
        return "preserve_defender_queue"
    if digest.get("current_production_population_cost"):
        return "size_1_existing_population_cost_queue"
    return str(digest.get("growth_block_reason") or "city_surface_safety")
