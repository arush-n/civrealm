"""Custom minigames: scoped training scenarios for individual roles.

Each spec wraps `civrealm/FreecivMinitask-v0` (or fullgame) with a reset
pattern + reward shaping + done predicate. Reward shaping pulls signals from
`info["minitask"]`, `info["llm_info"]`, and `info["scores"]` when present.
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
    id: str
    description: str
    env_factory: Callable[["MinigameSpec"], gymnasium.Env]
    reward_fn: Optional[RewardFn] = None
    done_fn: Optional[DoneFn] = None
    init_fn: Optional[InitFn] = None
    tags: Dict[str, Any] = field(default_factory=dict)
    max_steps: int = 1024


class CustomMinigameEnv:
    """Runs a MinigameSpec. Same step/reset interface as RoleMinitaskEnv."""

    def __init__(self, spec: MinigameSpec):
        self.spec = spec
        self._env: Optional[gymnasium.Env] = None
        self._steps = 0
        self._cum_base_reward = 0.0

    def reset(self, **kwargs):
        self._env = self.spec.env_factory(self.spec)
        if self.spec.init_fn is not None:
            self.spec.init_fn(self)
        self._steps = 0
        self._cum_base_reward = 0.0
        return self._env.reset(**kwargs)

    def step(self, action):
        self._steps += 1
        obs, base_reward, terminated, truncated, info = self._env.step(action)
        self._cum_base_reward += float(base_reward)
        info.setdefault("minigame", {})["cum_base_reward"] = self._cum_base_reward
        info["minigame"]["step"] = self._steps
        reward = float(base_reward)
        if self.spec.reward_fn is not None:
            reward = float(self.spec.reward_fn(obs, reward, info))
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


def list_minigames(role: Optional[str] = None) -> List[str]:
    if role is None:
        return list(MINIGAME_REGISTRY)
    return [k for k, s in MINIGAME_REGISTRY.items() if s.tags.get("role") == role]


# --- Helpers ----------------------------------------------------------------

def _fc_factory(task_type: str, level: str = "easy") -> Callable[[MinigameSpec], gymnasium.Env]:
    """Build a FreecivMinitask env with a specific task_type/level pinned."""
    import civrealm  # noqa: F401
    from civrealm.envs.freeciv_wrapper import LLMWrapper

    def make(_spec):
        env = gymnasium.make("civrealm/FreecivMinitask-v0")
        env = LLMWrapper(env)
        env.reset = _wrap_reset(env.reset, task_type, level)  # type: ignore[assignment]
        return env
    return make


def _fullgame_factory() -> Callable[[MinigameSpec], gymnasium.Env]:
    import civrealm  # noqa: F401
    from civrealm.envs.freeciv_wrapper import LLMWrapper

    def make(_spec):
        env = gymnasium.make("civrealm/FreecivBase-v0")
        env = LLMWrapper(env)
        return env
    return make


def _wrap_reset(orig_reset, task_type, level):
    def reset(**kwargs):
        kwargs.setdefault("minitask_pattern", {"type": task_type, "level": level})
        return orig_reset(**kwargs)
    return reset


def _llm(info: Dict[str, Any]) -> Dict[str, Any]:
    return (info or {}).get("llm_info") or {}


def _count(info: Dict[str, Any], field_name: str) -> int:
    section = _llm(info).get(field_name, {}) or {}
    if not isinstance(section, dict):
        return 0
    old_key = f"{field_name}_dict"
    if isinstance(section.get(old_key), dict):
        return len(section[old_key])
    return sum(1 for v in section.values() if isinstance(v, dict))


def _city_pop_total(info: Dict[str, Any]) -> int:
    cities = _llm(info).get("city", {}) or {}
    bag = cities.get("city_dict", cities)
    total = 0
    for rec in (bag or {}).values():
        if isinstance(rec, dict):
            total += int(rec.get("size") or rec.get("population") or 0)
    return total


def _has_tech(info: Dict[str, Any], name: str) -> bool:
    techs = _llm(info).get("tech", {}) or {}
    known = techs.get("researched") or techs.get("known") or []
    if isinstance(known, dict):
        known = list(known.keys())
    return name.lower() in [str(t).lower() for t in known]


# --- Minigame definitions ---------------------------------------------------

# 1. Military: hold against multi-civ assault.
register_minigame(MinigameSpec(
    id="coalition_defense_v1",
    description="Military: survive a coalition attack on your capital. "
                "Reward: +1 per turn alive, +5 per enemy unit killed, -10 per city lost.",
    env_factory=_fc_factory("battle_defend_city", "hard"),
    reward_fn=lambda obs, base_r, info: (
        base_r
        + 0.05  # per-step survival bonus
        + 0.5 * float((info.get("minitask") or {}).get("enemy_units_killed_delta", 0))
        - 2.0 * float((info.get("minitask") or {}).get("cities_lost_delta", 0))
    ),
    done_fn=lambda obs, info, s: (
        _count(info, "city") == 0  # all cities lost
        or s >= 40 * 12             # ~40 turns at avg 12 actions/turn
    ),
    tags={"role": "military", "difficulty": "hard"},
    max_steps=1500,
))


# 2. Governor: maximize total city population in 30 turns.
register_minigame(MinigameSpec(
    id="economy_boom_v1",
    description="Governor: grow total population as much as possible in 30 turns. "
                "Reward: delta(total_population) per step + small build bonus.",
    env_factory=_fc_factory("development_build_city", "normal"),
    reward_fn=lambda obs, base_r, info: (
        base_r + 0.2 * float((info.get("minitask") or {}).get("population_delta", 0))
    ),
    done_fn=lambda obs, info, s: int(info.get("turn", 0)) >= 30,
    tags={"role": "governor", "difficulty": "normal"},
    max_steps=900,
))


# 3. Diplomat: complete a tech-trade with a rival civ.
register_minigame(MinigameSpec(
    id="diplomacy_trade_v1",
    description="Diplomat: open contact, propose treaty, exchange one tech. "
                "Reward: +1 contact made, +5 treaty signed, +10 tech received.",
    env_factory=_fc_factory("diplomacy_trade_tech", "easy"),
    reward_fn=lambda obs, base_r, info: (
        base_r
        + 1.0 * float((info.get("minitask") or {}).get("contacts_made_delta", 0))
        + 5.0 * float((info.get("minitask") or {}).get("treaties_signed_delta", 0))
        + 10.0 * float((info.get("minitask") or {}).get("techs_traded_delta", 0))
    ),
    done_fn=lambda obs, info, s: (
        float((info.get("minitask") or {}).get("techs_traded", 0)) >= 1
        or int(info.get("turn", 0)) >= 25
    ),
    tags={"role": "diplomat", "difficulty": "easy"},
    max_steps=1000,
))


# 4. Engineer/Naval: settle on a different landmass.
register_minigame(MinigameSpec(
    id="naval_expansion_v1",
    description="Engineer+naval: build a boat, transport a settler, found a city "
                "on a tile not connected by land to your start.",
    env_factory=_fc_factory("development_transport", "normal"),
    reward_fn=lambda obs, base_r, info: (
        base_r
        + 0.5 * float((info.get("minitask") or {}).get("transports_built_delta", 0))
        + 2.0 * float((info.get("minitask") or {}).get("offshore_cities_delta", 0))
    ),
    done_fn=lambda obs, info, s: (
        float((info.get("minitask") or {}).get("offshore_cities", 0)) >= 1
        or int(info.get("turn", 0)) >= 50
    ),
    tags={"role": "engineer", "difficulty": "normal"},
    max_steps=1400,
))


# 5. Science: tech race -- reach Currency before turn 50.
register_minigame(MinigameSpec(
    id="tech_race_v1",
    description="Science: research Pottery -> Bronze Working -> Currency before turn 50. "
                "Reward: +1 per prerequisite tech, +10 for Currency.",
    env_factory=_fc_factory("development_build_city", "normal"),
    reward_fn=lambda obs, base_r, info: (
        base_r
        + (1.0 if _has_tech(info, "pottery") else 0.0)
        + (1.0 if _has_tech(info, "bronze working") else 0.0)
        + (10.0 if _has_tech(info, "currency") else 0.0)
    ),
    done_fn=lambda obs, info, s: (
        _has_tech(info, "currency") or int(info.get("turn", 0)) >= 50
    ),
    tags={"role": "science", "difficulty": "normal"},
    max_steps=1200,
))


# 6. Strategist (full-team): 50-turn objectives, full game.
register_minigame(MinigameSpec(
    id="full_team_50t_v1",
    description="Full team: 50-turn fullgame. Reward shaped by score delta + city count.",
    env_factory=_fc_factory("fullgame_50_turn_objectives", "easy"),
    reward_fn=lambda obs, base_r, info: (
        base_r + 0.05 * _count(info, "city") + 0.02 * _count(info, "unit")
    ),
    done_fn=lambda obs, info, s: int(info.get("turn", 0)) >= 50,
    tags={"role": "team", "difficulty": "normal"},
    max_steps=4096,
))
