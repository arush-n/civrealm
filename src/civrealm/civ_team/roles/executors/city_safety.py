"""Mechanical safety filters for city executor action surfaces."""
from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Mapping, Optional


def filter_population_risk_actions(ctx: Any, city_id: Any,
                                   legal: Iterable[str]) -> List[str]:
    """Remove city actions that can disband or damage a size-1 city."""
    return city_action_safety_report(ctx, city_id, legal)["candidate_legal_actions"]


def city_action_safety_report(ctx: Any, city_id: Any,
                              legal: Iterable[str],
                              *,
                              allow_tile_micro: Optional[bool] = None) -> Dict[str, Any]:
    """Return the filtered action surface plus the reasons actions were removed."""
    actions = list(legal or [])
    allow_tile_micro = _env_bool("CIVTEAM_ALLOW_CITY_TILE_MICRO") if allow_tile_micro is None else bool(allow_tile_micro)
    size = _city_size(ctx.observation, city_id)
    producing = _current_production(ctx, city_id)
    remembered_production = _recent_population_cost_queue(ctx, city_id)
    effective_production = producing or remembered_production
    current_queue_population_cost = bool(
        size is not None and size <= 1 and _population_cost_item(effective_production or "")
    )
    kept: List[str] = []
    blocked_actions: List[Dict[str, str]] = []
    reason_counts: Dict[str, int] = {}
    for action in actions:
        reason = _blocked_city_action_reason(
            ctx,
            city_id,
            action,
            effective_production,
            size or 999,
            allow_tile_micro=allow_tile_micro,
        )
        if reason:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            blocked_actions.append({"action": str(action), "reason": reason})
            ctx.blackboard.bump(f"governor.{reason}.blocked_action")
            continue
        kept.append(action)
    if blocked_actions:
        ctx.blackboard.log_event(
            f"city-safety filter blocked {len(blocked_actions)} city:{city_id} actions"
        )
    growth_blocked_by_filtered_actions = any(
        item["reason"] == "population_risk"
        and _is_growth_production(item["action"])
        for item in blocked_actions
    )
    queue_needs_preservation = (
        current_queue_population_cost
        and not _has_safe_growth_candidate(kept)
        and not _has_queue_completion_candidate(kept)
    )
    return {
        "city_id": city_id,
        "city_size": size,
        "current_production": producing,
        "remembered_production": remembered_production,
        "effective_production": effective_production,
        "current_production_population_cost": current_queue_population_cost,
        "queue_completion_candidate": _has_queue_completion_candidate(kept),
        "raw_legal_actions": actions,
        "candidate_legal_actions": kept,
        "blocked_actions": blocked_actions,
        "blocked_reasons": reason_counts,
        "growth_blocked": growth_blocked_by_filtered_actions or queue_needs_preservation,
        "growth_block_reason": (
            "size_1_existing_population_cost_queue"
            if queue_needs_preservation
            else "size_1_population_cost"
            if any(item["reason"] == "population_risk" for item in blocked_actions)
            else None
        ),
    }


def city_safety_digest(safety: Mapping[str, Any]) -> Dict[str, Any]:
    """Compact safety fields for traces, tensor memory, and actor context."""
    return {
        "city_size": safety.get("city_size"),
        "current_production": safety.get("current_production"),
        "remembered_production": safety.get("remembered_production"),
        "effective_production": safety.get("effective_production"),
        "current_production_population_cost": bool(
            safety.get("current_production_population_cost")
        ),
        "queue_completion_candidate": bool(
            safety.get("queue_completion_candidate")
        ),
        "blocked_actions": list(safety.get("blocked_actions") or []),
        "blocked_reasons": dict(safety.get("blocked_reasons") or {}),
        "growth_blocked": bool(safety.get("growth_blocked")),
        "growth_block_reason": safety.get("growth_block_reason"),
        "raw_legal_count": len(safety.get("raw_legal_actions") or []),
        "candidate_legal_count": len(safety.get("candidate_legal_actions") or []),
    }


def city_actor_context(ctx: Any, city_id: Any,
                       safety: Mapping[str, Any]) -> Dict[str, Any]:
    """Expose city-local executor context without selecting a production action."""
    return {
        "actor_kind": "city",
        "city_id": city_id,
        "size": safety.get("city_size"),
        "current_production": safety.get("current_production"),
        "remembered_production": safety.get("remembered_production"),
        "effective_production": safety.get("effective_production"),
        "current_production_population_cost": bool(
            safety.get("current_production_population_cost")
        ),
        "queue_completion_candidate": bool(
            safety.get("queue_completion_candidate")
        ),
        "growth_blocked": bool(safety.get("growth_blocked")),
        "growth_block_reason": safety.get("growth_block_reason"),
        "blocked_reasons": dict(safety.get("blocked_reasons") or {}),
        "city_plan": (ctx.blackboard.city_plans or {}).get(city_id),
        **_stage2_queue_context(ctx, city_id),
    }


def _stage2_queue_context(ctx: Any, city_id: Any) -> Dict[str, Any]:
    state = getattr(ctx.blackboard, "stage2_settler_timing", {}) or {}
    if not isinstance(state, Mapping):
        return {}
    queue_city = str(state.get("queue_city_id") or "")
    if queue_city and queue_city != str(city_id):
        return {}
    queue_turn = _int_or_none(state.get("queue_turn"))
    if queue_turn is None:
        return {}
    complete_turn = _int_or_none(state.get("complete_turn"))
    turn = _int_or_none(getattr(ctx.blackboard, "turn", None)) or queue_turn
    age = max(0, (complete_turn or turn) - queue_turn)
    return {
        "stage2_settler_queue_turn": queue_turn,
        "stage2_settler_queue_age_turns": age,
        "stage2_settler_complete_turn": complete_turn,
        "stage2_slow_settler_queue": bool(
            state.get("slow_queue_pressure") or (complete_turn is None and age > 12)
        ),
    }


def should_abstain_city_surface(safety: Mapping[str, Any]) -> bool:
    """Return true when changing production would be worse than preserving it."""
    if not safety.get("growth_blocked"):
        return False
    producing = _norm(safety.get("current_production"))
    candidates = [_norm(action) for action in safety.get("candidate_legal_actions") or []]
    if safety.get("current_production_population_cost") and not _has_safe_growth_candidate(candidates):
        return True
    if not any(token in producing for token in ("warrior", "phalanx", "granary")):
        return False
    if any("produce warriors" in action or "produce phalanx" in action for action in candidates):
        return False
    return not any(
        "settler" in action or "worker" in action or "granary" in action
        for action in candidates
    )


def _blocked_city_action_reason(ctx: Any, city_id: Any, action: str,
                                producing: Optional[str], size: int,
                                *,
                                allow_tile_micro: bool) -> Optional[str]:
    text = _norm(action)
    if _is_specialist_micro(text) and not _env_bool("CIVTEAM_ALLOW_CITY_SPECIALIST_MICRO"):
        return "specialist_micro"
    if _is_tile_micro(text) and not allow_tile_micro:
        return "tile_micro"
    if _is_tile_micro(text) and _recent_city_micro(ctx, city_id):
        return "city_micro_cooldown"
    if "city sell improvement" in text and not _env_bool("CIVTEAM_ALLOW_CITY_SELL"):
        return "sell_improvement"
    if (
        size <= 1
        and _risks_population_at_size_one(text, producing)
        and not _strategic_size_one_population_buy_allowed(ctx, producing)
    ):
        return "population_risk"
    if (
        size <= 1
        and "buy production" in text
        and _low_value_size_one_buy(ctx, city_id, producing)
        and not _strategic_size_one_population_buy_allowed(ctx, producing)
    ):
        return "low_value_buy"
    if size <= 1 and "produce " in text and _low_value_growth_incubation_production(
        ctx, city_id, text
    ):
        return "growth_incubation_low_value"
    return None


def _risks_population_at_size_one(action: str, producing: Optional[str]) -> bool:
    if "buy production" not in action:
        return False
    return producing is None or _population_cost_item(producing)


def _low_value_size_one_buy(ctx: Any, city_id: Any, producing: Optional[str]) -> bool:
    """Avoid spending gold to rush non-critical size-one queues."""
    production = _norm(producing)
    if any(token in production for token in ("granary", "aqueduct", "city walls")):
        return False
    plan = _city_plan(ctx, city_id)
    focus = _norm(plan.get("focus")) if isinstance(plan, Mapping) else ""
    if focus == "defense":
        return False
    fronts = getattr(ctx.blackboard, "fronts", {}) or {}
    try:
        max_threat = float(fronts.get("max_threat") or 0.0)
    except (TypeError, ValueError):
        max_threat = 0.0
    return max_threat < 0.55


def _strategic_size_one_population_buy_allowed(ctx: Any,
                                               producing: Optional[str]) -> bool:
    production = _norm(producing)
    if "settler" not in production:
        return False
    plan = getattr(ctx.blackboard, "action_economy_plan", {}) or {}
    if not isinstance(plan, Mapping):
        return False
    if str(plan.get("mode") or "") != "expansion_output_bottleneck":
        return False
    try:
        pressure = float(plan.get("pressure", 0.0) or 0.0)
    except (TypeError, ValueError):
        pressure = 0.0
    if pressure < 0.85:
        return False
    evidence = plan.get("evidence") if isinstance(plan.get("evidence"), Mapping) else {}
    try:
        city_count = int(evidence.get("city_count"))
        target_city_floor = int(evidence.get("target_city_floor"))
    except (TypeError, ValueError):
        return False
    try:
        settlement_action_count = int(evidence.get("settlement_action_count", 0) or 0)
    except (TypeError, ValueError):
        settlement_action_count = 0
    projected = city_count + max(0, settlement_action_count)
    return city_count >= 2 and projected < target_city_floor


def _low_value_growth_incubation_production(ctx: Any, city_id: Any,
                                            action: str) -> bool:
    plan = _city_plan(ctx, city_id)
    focus = _norm(plan.get("focus")) if isinstance(plan, Mapping) else ""
    if focus not in {"growth_incubation", "growth incubation"}:
        return False
    fronts = getattr(ctx.blackboard, "fronts", {}) or {}
    try:
        max_threat = float(fronts.get("max_threat") or 0.0)
    except (TypeError, ValueError):
        max_threat = 0.0
    if max_threat >= 0.55:
        return False
    return not any(
        token in action
        for token in (
            "produce granary",
            "produce aqueduct",
            "produce settlers",
            "produce workers",
            "produce warriors",
            "produce phalanx",
        )
    )


def _is_growth_production(action: str) -> bool:
    text = _norm(action)
    return "produce settlers" in text or "produce workers" in text


def _has_safe_growth_candidate(actions: Iterable[str]) -> bool:
    text = " | ".join(_norm(action) for action in actions)
    return any(token in text for token in ("produce granary", "granary", "aqueduct"))


def _has_queue_completion_candidate(actions: Iterable[str]) -> bool:
    return any("buy production" in _norm(action) for action in actions)


def _population_cost_item(value: str) -> bool:
    text = _norm(value)
    return "settler" in text or "worker" in text


def _city_size(observation: Any, city_id: Any) -> Optional[int]:
    rec = _city_record(observation, city_id)
    for key in ("size", "population", "pop_size"):
        if key in rec:
            try:
                return int(rec[key])
            except (TypeError, ValueError):
                return None
    return None


def _current_production(ctx: Any, city_id: Any) -> Optional[str]:
    actor = (
        ((ctx.info or {}).get("llm_info") or {})
        .get("city", {})
        .get(city_id)
    )
    if actor is None:
        actor = (
            ((ctx.info or {}).get("llm_info") or {})
            .get("city", {})
            .get(str(city_id))
        )
    observations = actor.get("observations", {}) if isinstance(actor, Mapping) else {}
    producing = observations.get("producing") if isinstance(observations, Mapping) else None
    return str(producing) if producing else None


def _city_plan(ctx: Any, city_id: Any) -> Mapping[str, Any]:
    plans = getattr(ctx.blackboard, "city_plans", {}) or {}
    rec = plans.get(city_id)
    if rec is None:
        rec = plans.get(str(city_id), {})
    return rec if isinstance(rec, Mapping) else {}


def _city_record(observation: Any, city_id: Any) -> Mapping[str, Any]:
    cities = (observation if isinstance(observation, Mapping) else {}).get("city") or {}
    rec = cities.get(city_id)
    if rec is None:
        rec = cities.get(str(city_id), {})
    return rec if isinstance(rec, Mapping) else {}


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _norm(value: Any) -> str:
    return str(value or "").lower().replace("_", " ")


def _is_tile_micro(text: str) -> bool:
    return text.startswith("city work ") or text.startswith("city unwork ")


def _is_specialist_micro(text: str) -> bool:
    return text.startswith("city change specialist ")


def _recent_city_micro(ctx: Any, city_id: Any, *, window_turns: int = 3) -> bool:
    try:
        current_turn = int(getattr(ctx.blackboard, "turn", -1))
    except (TypeError, ValueError):
        current_turn = -1
    for record in reversed(getattr(ctx.blackboard, "interaction_trace", []) or []):
        if not isinstance(record, Mapping):
            continue
        action = record.get("action") if isinstance(record.get("action"), Mapping) else {}
        if str(action.get("ctrl_type") or "") != "city":
            continue
        if str(action.get("actor_id")) != str(city_id):
            continue
        name = _norm(action.get("action_name"))
        if not _is_tile_micro(name):
            continue
        try:
            turn = int(record.get("turn", -10_000))
        except (TypeError, ValueError):
            turn = -10_000
        return current_turn < 0 or current_turn - turn <= int(window_turns)
    return False


def _recent_population_cost_queue(ctx: Any, city_id: Any, *,
                                  window_turns: int = 6) -> Optional[str]:
    try:
        current_turn = int(getattr(ctx.blackboard, "turn", -1))
    except (TypeError, ValueError):
        current_turn = -1
    for record in reversed(getattr(ctx.blackboard, "interaction_trace", []) or []):
        if not isinstance(record, Mapping):
            continue
        action = record.get("action") if isinstance(record.get("action"), Mapping) else {}
        if str(action.get("ctrl_type") or "") != "city":
            continue
        if str(action.get("actor_id")) != str(city_id):
            continue
        name = _norm(action.get("action_name"))
        try:
            turn = int(record.get("turn", -10_000))
        except (TypeError, ValueError):
            turn = -10_000
        if current_turn >= 0 and current_turn - turn > int(window_turns):
            return None
        if "produce settlers" in name:
            return "Settlers"
        if "produce workers" in name:
            return "Workers"
        if name.startswith("produce "):
            return None
    return None


def _env_bool(name: str) -> bool:
    raw = os.getenv(name)
    return bool(raw and raw.strip().lower() in {"1", "true", "yes", "on"})
