"""Role-filtered minitask env: only one role is active; teammates are frozen heuristics.

Training a single role on a minitask lets its policy converge with dense reward
and low variance before the full-team game. The active role's CivTeam contains
heuristic versions of every other role.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import civrealm  # noqa: F401
import gymnasium

from civrealm.envs.freeciv_wrapper import LLMWrapper
from civrealm.civ_team import CivTeam


class RoleMinitaskEnv:
    """Thin driver around FreecivMinitaskEnv that exposes only the target role.

    Contract:
      reset() -> (obs, info)
      step(action_tuple) -> (obs, reward, terminated, truncated, info)
    """

    def __init__(self,
                 role: str,
                 minitask_type: str,
                 level: str = "easy",
                 max_steps: int = 1024,
                 client_port: Optional[int] = None,
                 reset_retries: int = 3,
                 reset_backoff_seconds: float = 0.0,
                 freeciv_timeouts: Optional[Dict[str, Any]] = None,
                 teammate_kwargs: Optional[Dict[str, Any]] = None):
        self.role = role
        self.minitask_type = minitask_type
        self.level = level
        self.max_steps = max_steps
        self.client_port = client_port
        self.reset_retries = max(1, int(reset_retries))
        self.reset_backoff_seconds = max(0.0, float(reset_backoff_seconds))
        self.freeciv_timeouts = {
            str(key): value for key, value in (freeciv_timeouts or {}).items()
            if value is not None
        }
        self.teammate_kwargs = teammate_kwargs or {}
        self._env = None
        self._team: Optional[CivTeam] = None
        self._steps = 0
        self._last_close_error: Optional[Exception] = None
        self._reset_failures: list[dict[str, str]] = []

    def reset(self):
        last_error: Optional[Exception] = None
        self._reset_failures = []
        for attempt in range(self.reset_retries):
            self.close()
            make_kwargs = {}
            if self.client_port is not None:
                make_kwargs["client_port"] = self.client_port
            if self.freeciv_timeouts:
                make_kwargs["timeouts"] = dict(self.freeciv_timeouts)
            self._env = gymnasium.make("civrealm/FreecivMinitask-v0", **make_kwargs)
            self._env = LLMWrapper(self._env)
            self._team = CivTeam(**self.teammate_kwargs)
            kw = {"minitask_pattern": {"type": self.minitask_type, "level": self.level}}
            try:
                obs, info = self._env.reset(**kw)
                self._steps = 0
                return obs, info
            except Exception as exc:
                last_error = exc
                self._reset_failures.append({
                    "attempt": str(attempt + 1),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
                self.close()
                if attempt + 1 < self.reset_retries and self.reset_backoff_seconds:
                    time.sleep(self.reset_backoff_seconds)
        raise RuntimeError(
            f"failed to reset role minitask {self.minitask_type!r} "
            f"for role {self.role!r} after {self.reset_retries} attempts"
        ) from last_error

    def teammate_action(self, obs, info):
        """Returns the full CivTeam's chosen action, which lets other roles play heuristic."""
        return self._team.act(obs, info)

    def step(self, action: Optional[Tuple[str, int, str]]):
        self._steps += 1
        obs, reward, terminated, truncated, info = self._env.step(action)
        if self._steps >= self.max_steps:
            truncated = True
        return obs, reward, terminated, truncated, info

    def close(self):
        try:
            if self._env is not None:
                try:
                    self._env.close()
                except Exception as exc:
                    self._last_close_error = exc
        finally:
            self._env = None
            self._team = None


def make_role_env(role: str, minitask_type: str, **kwargs) -> RoleMinitaskEnv:
    return RoleMinitaskEnv(role=role, minitask_type=minitask_type, **kwargs)
