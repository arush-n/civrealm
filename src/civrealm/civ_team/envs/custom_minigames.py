"""Custom minigames: write new training scenarios we design ourselves.

CivRealm ships scripted savegame-based minitasks (battle_*, development_*).
Anything that isn't covered there — diplomacy drills, economy shock scenarios,
coalition warfare, specific coordination puzzles — we implement here by:

  1. Defining a MinigameSpec (how to initialize, custom reward, done predicate).
  2. Registering it in MINIGAME_REGISTRY.
  3. Using it in CurriculumStage.custom.

A custom minigame wraps FreecivBaseEnv so Freeciv handles the simulation, and
overlays our own reward and done logic. For a pure toy env (no Freeciv), just
subclass gym.Env directly and register the factory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import gymnasium


RewardFn = Callable[[Any, float, Dict[str, Any]], float]
DoneFn = Callable[[Any, Dict[str, Any], int], bool]
InitFn = Callable[["CustomMinigameEnv"], None]


@dataclass
class MinigameSpec:
    """Specification for a custom training minigame.

    env_factory: callable returning a gymnasium.Env. Receives the spec as arg.
    reward_fn:   (obs, base_reward, info) -> shaped reward. Optional.
    done_fn:     (obs, info, step_count) -> True to terminate. Optional.
    init_fn:     runs once after env is built (e.g. issue server cmds). Optional.
    tags:        freeform, e.g. {"role": "diplomat", "difficulty": "easy"}.
    """
    id: str
    description: str
    env_factory: Callable[["MinigameSpec"], gymnasium.Env]
    reward_fn: Optional[RewardFn] = None
    done_fn: Optional[DoneFn] = None
    init_fn: Optional[InitFn] = None
    tags: Dict[str, Any] = field(default_factory=dict)
    max_steps: int = 1024


class CustomMinigameEnv:
    """Runs a MinigameSpec. Not a gym.Env itself; same interface as RoleMinitaskEnv."""

    def __init__(self, spec: MinigameSpec):
        self.spec = spec
        self._env: Optional[gymnasium.Env] = None
        self._steps = 0

    def reset(self, **kwargs):
        self._env = self.spec.env_factory(self.spec)
        if self.spec.init_fn is not None:
            self.spec.init_fn(self)
        self._steps = 0
        return self._env.reset(**kwargs)

    def step(self, action):
        self._steps += 1
        obs, reward, terminated, truncated, info = self._env.step(action)
        if self.spec.reward_fn is not None:
            reward = self.spec.reward_fn(obs, float(reward), info)
        if self.spec.done_fn is not None and self.spec.done_fn(obs, info, self._steps):
            terminated = True
        if self._steps >= self.spec.max_steps:
            truncated = True
        return obs, reward, terminated, truncated, info

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None


MINIGAME_REGISTRY: Dict[str, MinigameSpec] = {}


def register_minigame(spec: MinigameSpec) -> MinigameSpec:
    if spec.id in MINIGAME_REGISTRY:
        raise ValueError(f"minigame id {spec.id!r} already registered")
    MINIGAME_REGISTRY[spec.id] = spec
    return spec


# --- Example custom minigames ------------------------------------------------
# These are *specs* for minigames we intend to build. The env_factories are
# intentionally thin wrappers over FreecivMinitaskEnv + reward shaping; extend
# them with custom scripted savegames as you design them.

def _fc_factory(task_type: str, level: str = "easy") -> Callable[[MinigameSpec], gymnasium.Env]:
    import civrealm  # noqa: F401
    from civrealm.envs.freeciv_wrapper import LLMWrapper

    def make(_spec):
        env = gymnasium.make("civrealm/FreecivMinitask-v0")
        env = LLMWrapper(env)
        env.reset = _wrap_reset(env.reset, task_type, level)  # type: ignore[assignment]
        return env
    return make


def _wrap_reset(orig_reset, task_type, level):
    def reset(**kwargs):
        kwargs.setdefault("minitask_pattern", {"type": task_type, "level": level})
        return orig_reset(**kwargs)
    return reset


register_minigame(MinigameSpec(
    id="speed_settle_v1",
    description="Governor/Engineer: found 3 cities as fast as possible. "
                "Reward shaped by cities_founded per turn.",
    env_factory=_fc_factory("development_build_city", "easy"),
    reward_fn=lambda obs, base_r, info:
        base_r + 0.1 * ((info.get("minitask") or {}).get("cities_built", 0)),
    done_fn=lambda obs, info, s:
        (info.get("minitask") or {}).get("cities_built", 0) >= 3,
    tags={"role": "engineer", "difficulty": "easy"},
    max_steps=800,
))


register_minigame(MinigameSpec(
    id="defensive_hold_v1",
    description="Military: hold a city under attack for N turns.",
    env_factory=_fc_factory("battle_defend_city", "easy"),
    tags={"role": "military", "difficulty": "easy"},
    max_steps=600,
))


register_minigame(MinigameSpec(
    id="tech_dash_v1",
    description="Science+Governor: research Pottery, Bronze Working, Currency before turn 40.",
    env_factory=_fc_factory("fullgame_50_turn_objectives", "easy"),
    reward_fn=lambda obs, base_r, info: base_r,  # shape later
    tags={"role": "science", "difficulty": "medium"},
    max_steps=1600,
))


# Note: diplomacy and economy-shock scenarios require custom savegames. Wire
# them the same way once those saves exist; drop the .sav into Freeciv's saves
# dir and reference them via a new MinitaskType (or do a scripted setup via
# civ_controller.set_parameter commands).
