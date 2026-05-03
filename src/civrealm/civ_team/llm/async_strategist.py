"""Non-blocking Strategist: spawns LLM calls on a background thread.

The hot loop never waits for Ollama. When a new plan is ready, it replaces
the cached GoalVector used by subsequent steps. Until the first plan arrives,
the heuristic fallback is used.

Combine with LRUCache for when the state signature matches a prior call.
"""
from __future__ import annotations

import copy
import os
import threading
from typing import Any, Optional

from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.llm.cache import LRUCache, state_signature
from civrealm.civ_team.llm.strategist_adapter import OllamaStrategist
from civrealm.civ_team.roles.base import RoleContext


class AsyncStrategist:
    """Drop-in replacement for OllamaStrategist that doesn't block."""

    def __init__(self, inner: Optional[OllamaStrategist] = None,
                 cache: Optional[LRUCache] = None,
                 first_plan_timeout: Optional[float] = None):
        self.inner = inner or OllamaStrategist()
        self.cache = cache or LRUCache(capacity=256)
        if first_plan_timeout is None:
            first_plan_timeout = float(
                os.getenv("CIVTEAM_ASYNC_FIRST_PLAN_TIMEOUT", "0") or 0
            )
        self.first_plan_timeout = max(0.0, float(first_plan_timeout))
        self._last_plan: Optional[GoalVector] = None
        self._lock = threading.Lock()
        self._in_flight = False
        self._plan_ready = threading.Event()

    def plan(self, ctx) -> Optional[GoalVector]:
        key = state_signature(
            ctx.info,
            observation=getattr(ctx, "observation", None),
            blackboard=getattr(ctx, "blackboard", None),
        )
        hit = self.cache.get(key)
        if hit is not None:
            if getattr(ctx, "blackboard", None) is not None:
                ctx.blackboard.bump("llm.cache_hit.strategist")
                ctx.blackboard.bump("llm.cache.hit.strategist")
            return hit
        if getattr(ctx, "blackboard", None) is not None:
            ctx.blackboard.bump("llm.cache.miss.strategist")

        # Kick a background plan if nothing is running.
        started = False
        snapshot = None
        blackboard = getattr(ctx, "blackboard", None)
        with self._lock:
            current = self._last_plan
            if not self._in_flight:
                snapshot = _snapshot_context(ctx)
                self._in_flight = True
                self._plan_ready.clear()
                started = True
        if started:
            if blackboard is not None:
                blackboard.bump("llm.async.started.strategist")
                blackboard.bump("llm.call")
                blackboard.bump("llm.call.strategist")
            t = threading.Thread(
                target=self._run,
                args=(snapshot, key, blackboard),
                daemon=True,
            )
            t.start()

        # Strict smoke tests can block once so the trace proves the LLM path.
        if current is None and self.first_plan_timeout > 0.0:
            self._plan_ready.wait(self.first_plan_timeout)

        # Return whatever is most recent; None -> role falls back visibly.
        with self._lock:
            return self._last_plan

    def _run(self, ctx, key: str, live_blackboard: Optional[TeamBlackboard]) -> None:
        try:
            metrics_before = dict(getattr(getattr(ctx, "blackboard", None), "metrics", {}) or {})
            plan = self.inner.plan(ctx)
            if plan is not None:
                with self._lock:
                    self._last_plan = plan
                metrics_after = getattr(getattr(ctx, "blackboard", None), "metrics", {}) or {}
                repair_fired = (
                    float(metrics_after.get("llm.retry.strategist.contract", 0.0))
                    > float(metrics_before.get("llm.retry.strategist.contract", 0.0))
                    or float(metrics_after.get("llm.retry.strategist", 0.0))
                    > float(metrics_before.get("llm.retry.strategist", 0.0))
                )
                if repair_fired:
                    if live_blackboard is not None:
                        live_blackboard.bump("llm.cache.skip.repair.strategist")
                else:
                    self.cache.put(key, plan)
                if live_blackboard is not None:
                    live_blackboard.log_event("async strategist: new plan ready")
                    live_blackboard.bump("llm.async.ready.strategist")
        except Exception as exc:
            if live_blackboard is not None:
                live_blackboard.log_event(f"async strategist failed: {exc!r}")
                live_blackboard.bump("llm.async.failed.strategist")
        finally:
            with self._lock:
                self._in_flight = False
            self._plan_ready.set()


def _snapshot_context(ctx: Any) -> RoleContext:
    """Copy the mutable game context before handing it to a worker thread."""
    source_bb = getattr(ctx, "blackboard", TeamBlackboard())
    bb = TeamBlackboard(civ_id=getattr(source_bb, "civ_id", None))
    for name in (
        "turn",
        "goals",
        "last_strategist_turn",
        "recent_events",
        "metrics",
        "completed_actors_this_turn",
        "opening_plan",
        "strategy_directive",
        "environment_frame",
        "foreign_relations",
        "fronts",
        "city_plans",
        "strategic_flags",
        "logistics_plan",
        "city_health_plan",
        "territory_plan",
        "opponent_beliefs",
        "verification_audit",
        "rollout_plan",
        "wargame_forecasts",
        "historical_doctrine",
        "world_delta",
        "doctrine_journal",
        "plan_ledger",
        "training_priorities",
        "government_plan",
        "government_contexts",
        "government_delegations",
        "tensor_task_board",
        "latent_requests",
        "review_decisions",
        "subagent_reports",
        "council_trace",
        "handoff_trace",
        "ecosystem",
        "memory",
        "agent_states",
        "information_bus",
    ):
        if hasattr(source_bb, name):
            setattr(bb, name, _safe_copy(getattr(source_bb, name)))
    return RoleContext(
        observation=_safe_copy(getattr(ctx, "observation", {})),
        info=_safe_copy(getattr(ctx, "info", {}) or {}),
        blackboard=bb,
        already_planned_actors=set(
            getattr(ctx, "already_planned_actors", set()) or set()
        ),
    )


def _safe_copy(value: Any) -> Any:
    try:
        return copy.deepcopy(value)
    except Exception:
        return value
