"""Role-filtered minitask env: only one role is active; teammates are frozen heuristics.

Training a single role on a minitask lets its policy converge with dense reward
and low variance before the full-team game. The active role's CivTeam contains
heuristic versions of every other role.
"""
from __future__ import annotations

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
                 teammate_kwargs: Optional[Dict[str, Any]] = None):
        self.role = role
        self.minitask_type = minitask_type
        self.level = level
        self.max_steps = max_steps
        self.client_port = client_port
        self.teammate_kwargs = teammate_kwargs or {}
        self._env = None
        self._team: Optional[CivTeam] = None
        self._steps = 0

    def reset(self):
        self._env = gymnasium.make("civrealm/FreecivMinitask-v0")
        self._env = LLMWrapper(self._env)
        self._team = CivTeam(**self.teammate_kwargs)
        kw = {"minitask_pattern": {"type": self.minitask_type, "level": self.level}}
        if self.client_port is not None:
            kw["client_port"] = self.client_port
        obs, info = self._env.reset(**kw)
        self._steps = 0
        return obs, info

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
                self._env.close()
        finally:
            self._env = None
            self._team = None


def make_role_env(role: str, minitask_type: str, **kwargs) -> RoleMinitaskEnv:
    return RoleMinitaskEnv(role=role, minitask_type=minitask_type, **kwargs)
