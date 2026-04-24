"""Non-blocking Strategist: spawns LLM calls on a background thread.

The hot loop never waits for Ollama. When a new plan is ready, it replaces
the cached GoalVector used by subsequent steps. Until the first plan arrives,
the heuristic fallback is used.

Combine with LRUCache for when the state signature matches a prior call.
"""
from __future__ import annotations

import threading
from typing import Optional

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.llm.cache import LRUCache, state_signature
from civrealm.civ_team.llm.strategist_adapter import OllamaStrategist


class AsyncStrategist:
    """Drop-in replacement for OllamaStrategist that doesn't block."""

    def __init__(self, inner: Optional[OllamaStrategist] = None,
                 cache: Optional[LRUCache] = None):
        self.inner = inner or OllamaStrategist()
        self.cache = cache or LRUCache(capacity=256)
        self._last_plan: Optional[GoalVector] = None
        self._lock = threading.Lock()
        self._in_flight = False

    def plan(self, ctx) -> Optional[GoalVector]:
        key = state_signature(ctx.info)
        hit = self.cache.get(key)
        if hit is not None:
            return hit

        # Kick a background plan if nothing is running.
        if not self._in_flight:
            self._in_flight = True
            t = threading.Thread(target=self._run, args=(ctx, key), daemon=True)
            t.start()
        # Return whatever is most recent; None -> role falls back to heuristic.
        with self._lock:
            return self._last_plan

    def _run(self, ctx, key: str) -> None:
        try:
            plan = self.inner.plan(ctx)
            if plan is not None:
                with self._lock:
                    self._last_plan = plan
                self.cache.put(key, plan)
                ctx.blackboard.log_event("async strategist: new plan ready")
        except Exception as exc:
            ctx.blackboard.log_event(f"async strategist failed: {exc!r}")
        finally:
            self._in_flight = False
