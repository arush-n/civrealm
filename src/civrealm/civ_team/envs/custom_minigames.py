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
    def make(_spec):
        import civrealm  # noqa: F401
        from civrealm.envs.freeciv_wrapper import LLMWrapper

        env = gymnasium.make("civrealm/FreecivMinitask-v0")
        env = LLMWrapper(env)
        env.reset = _wrap_reset(env.reset, task_type, level)  # type: ignore[assignment]
        return env
    return make


class _GovernorPolicySurfaceEnv(gymnasium.Env):
    """Small in-process city-action surface for PPO sample-flow diagnostics."""

    metadata = {"render_modes": []}

    def __init__(self, max_steps: int = 8):
        super().__init__()
        self.max_steps = max(1, int(max_steps))
        self._step = 0

    def reset(self, **kwargs):
        self._step = 0
        return self._obs(), self._info()

    def step(self, action):
        self._step += 1
        reward = 1.0 if _action_name(action) == "produce Settlers" else 0.25
        terminated = self._step >= self.max_steps
        return self._obs(), reward, terminated, False, self._info()

    def _obs(self) -> Dict[str, Any]:
        return {
            "city": {
                11: {
                    "owner": 0,
                    "name": "Probe City",
                    "size": 2 + (self._step % 2),
                    "surplus_food": 2,
                    "surplus_shield": 2,
                    "turns_to_prod_complete": 5,
                },
            },
            "unit": {},
            "others_unit": {},
        }

    def _info(self) -> Dict[str, Any]:
        return {
            "turn": self._step + 1,
            "my_player_id": 0,
            "available_actions": {
                "city": {
                    11: {
                        "produce Settlers": True,
                        "produce Warriors": True,
                    },
                },
            },
        }


def _policy_surface_governor_factory(spec: MinigameSpec) -> gymnasium.Env:
    return _GovernorPolicySurfaceEnv(max_steps=min(spec.max_steps, 8))


def _action_name(action: Any) -> str:
    if isinstance(action, (list, tuple)) and len(action) >= 3:
        return str(action[2])
    return str(action)


def _wrap_reset(orig_reset, task_type, level):
    def reset(**kwargs):
        kwargs.setdefault("minitask_pattern", {"type": task_type, "level": level})
        return orig_reset(**kwargs)
    return reset


def _turn(info: Dict[str, Any]) -> int:
    try:
        return int((info or {}).get("turn", 0))
    except (TypeError, ValueError):
        return 0


def _count(info: Dict[str, Any], obs: Any, field: str) -> int:
    try:
        from civrealm.civ_team.runtime.domain_model.state_summary import count_entities
        return count_entities(info or {}, obs, field)
    except Exception:
        return 0


def _mini_score(info: Dict[str, Any]) -> float:
    minitask = (info or {}).get("minitask") or {}
    try:
        return float(minitask.get("mini_score", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _contains_text(value: Any, needle: str) -> bool:
    needle = needle.lower()
    if isinstance(value, dict):
        return any(_contains_text(k, needle) or _contains_text(v, needle)
                   for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return any(_contains_text(v, needle) for v in value)
    return needle in str(value).lower()


def _source_tags(role: str, source: str, difficulty: str,
                 objective: str) -> Dict[str, Any]:
    return {
        "role": role,
        "difficulty": difficulty,
        "source_minitask": source,
        "objective": objective,
    }


def _settle_3_reward(obs: Any, base_r: float, info: Dict[str, Any]) -> float:
    cities = _count(info, obs, "city")
    turn = _turn(info)
    return base_r + 0.2 * min(cities, 3) - 0.005 * min(turn, 30)


def _settle_3_done(obs: Any, info: Dict[str, Any], step_count: int) -> bool:
    return _count(info, obs, "city") >= 3 or _turn(info) >= 30


def _survive_attack_reward(obs: Any, base_r: float, info: Dict[str, Any]) -> float:
    own_cities = _count(info, obs, "city")
    own_units = _count(info, obs, "unit")
    enemy_units = _count(info, obs, "others_unit")
    return base_r + 0.15 * own_cities + 0.02 * own_units - 0.01 * enemy_units


def _survive_attack_done(obs: Any, info: Dict[str, Any], step_count: int) -> bool:
    return _turn(info) >= 40 or (_turn(info) > 0 and _count(info, obs, "city") <= 0)


def _tech_currency_reward(obs: Any, base_r: float, info: Dict[str, Any]) -> float:
    found_currency = _contains_text({"obs": obs, "info": info}, "currency")
    return base_r + (1.0 if found_currency else 0.0) + 0.01 * _mini_score(info)


def _tech_currency_done(obs: Any, info: Dict[str, Any], step_count: int) -> bool:
    return _contains_text({"obs": obs, "info": info}, "currency") or _turn(info) >= 40


register_minigame(MinigameSpec(
    id="speed_settle_v1",
    description="Governor/Engineer: found 3 cities as fast as possible. "
                "Reward shaped by cities_founded per turn.",
    env_factory=_fc_factory("development_build_city", "easy"),
    reward_fn=_settle_3_reward,
    done_fn=_settle_3_done,
    tags=_source_tags(
        "engineer", "development_build_city", "easy", "settle quickly"),
    max_steps=800,
))


register_minigame(MinigameSpec(
    id="ppo_governor_policy_surface_v1",
    description="Fast in-process governor city-action surface for PPO sample-flow diagnostics.",
    env_factory=_policy_surface_governor_factory,
    tags=_source_tags(
        "governor", "synthetic_policy_surface", "diagnostic", "PPO sample flow"),
    max_steps=8,
))


register_minigame(MinigameSpec(
    id="settle_3_cities_30t_v1",
    description="Engineer/Governor: settle or retain 3 cities by turn 30.",
    env_factory=_fc_factory("development_build_city", "easy"),
    reward_fn=_settle_3_reward,
    done_fn=_settle_3_done,
    tags=_source_tags(
        "engineer", "development_build_city", "easy", "3 cities by turn 30"),
    max_steps=900,
))


register_minigame(MinigameSpec(
    id="defensive_hold_v1",
    description="Military: hold a city under attack for N turns.",
    env_factory=_fc_factory("battle_defend_city", "easy"),
    reward_fn=_survive_attack_reward,
    done_fn=_survive_attack_done,
    tags=_source_tags(
        "military", "battle_defend_city", "easy", "hold city under attack"),
    max_steps=600,
))


register_minigame(MinigameSpec(
    id="survive_two_civ_attack_40t_v1",
    description="Military/Diplomat: survive pressure for 40 turns while preserving a city.",
    env_factory=_fc_factory("battle_defend_city", "normal"),
    reward_fn=_survive_attack_reward,
    done_fn=_survive_attack_done,
    tags=_source_tags(
        "military", "battle_defend_city", "normal", "survive to turn 40"),
    max_steps=1200,
))


register_minigame(MinigameSpec(
    id="tech_dash_v1",
    description="Science+Governor: research Pottery, Bronze Working, Currency before turn 40.",
    env_factory=_fc_factory("fullgame_50_turn_objectives", "easy"),
    reward_fn=_tech_currency_reward,
    done_fn=_tech_currency_done,
    tags=_source_tags(
        "science", "fullgame_50_turn_objectives", "medium", "currency by turn 40"),
    max_steps=1600,
))


register_minigame(MinigameSpec(
    id="currency_by_turn_40_v1",
    description="Science/Governor: reach Currency signal before turn 40.",
    env_factory=_fc_factory("fullgame_50_turn_objectives", "normal"),
    reward_fn=_tech_currency_reward,
    done_fn=_tech_currency_done,
    tags=_source_tags(
        "science", "fullgame_50_turn_objectives", "normal", "currency by turn 40"),
    max_steps=1600,
))


# Note: diplomacy and economy-shock scenarios require custom savegames. Wire
# them the same way once those saves exist; drop the .sav into Freeciv's saves
# dir and reference them via a new MinitaskType (or do a scripted setup via
# civ_controller.set_parameter commands).
