"""Training wrappers for the small agent-civ arena.

The core arena lets complete civilizations interact. These wrappers expose
stable single-agent Gym-style tasks: one trains a specific executor role while
scripted teammates/opponents fill the rest, and one trains high-level strategy
selection for the whole civilization.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import gymnasium as gym
from gymnasium import spaces

from civrealm.civ_team.envs.civ_arena import (
    ArenaAction,
    MultiCivArenaEnv,
    ScriptedArenaCivAgent,
    STRATEGY_STYLES,
    make_arena_scenario,
)
from civrealm.civ_team.envs.quests import quest_step_bonus


class ArenaRoleTrainingEnv(gym.Env):
    """Train one role action while a full civ still plays around it."""

    metadata = {"render_modes": []}

    def __init__(self,
                 role: str,
                 scenario_id: str = "balanced_duel",
                 controlled_civ: int = 0,
                 teammate_style: str = "balanced",
                 opponent_style: str = "balanced",
                 objective_id: str = "score_delta",
                 max_turns: int = 30):
        super().__init__()
        self.role = role
        self.controlled_civ = controlled_civ
        self.teammate = ScriptedArenaCivAgent(teammate_style, source="teammate_script")
        self.opponent = ScriptedArenaCivAgent(opponent_style, source="opponent_script")
        self.objective_id = objective_id
        self.env = MultiCivArenaEnv(make_arena_scenario(scenario_id, max_turns=max_turns))
        self._obs: Dict[int, Dict[str, Any]] = {}
        self._legal: list[ArenaAction] = []
        self.action_space = spaces.Discrete(1)
        self.observation_space = spaces.Dict({})

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        self._obs, info = self.env.reset(seed=seed, options=options)
        self._refresh_legal()
        return self._obs[self.controlled_civ], self._info(info)

    def step(self, action):
        self._refresh_legal()
        index = int(action)
        if index < 0 or index >= len(self._legal):
            chosen = self._legal[0]
        else:
            chosen = self._legal[index]
        chosen = ArenaAction(
            role=chosen.role,
            kind=chosen.kind,
            target_civ=chosen.target_civ,
            value=chosen.value,
            params=dict(chosen.params),
            source="learner",
        )
        teammate_actions = [
            a for a in self.teammate.act(self._obs[self.controlled_civ])
            if a.role != self.role
        ]
        actions = {
            self.controlled_civ: teammate_actions + [chosen],
            1 - self.controlled_civ: self.opponent.act(self._obs[1 - self.controlled_civ]),
        }
        self._obs, rewards, terminated, truncated, info = self.env.step(actions)
        self._refresh_legal()
        shaped = float(rewards[self.controlled_civ]) + _role_bonus(
            self.role, chosen, info, self.controlled_civ, self.objective_id,
        ) + quest_step_bonus(self.objective_id, info, self.controlled_civ)
        return self._obs[self.controlled_civ], shaped, terminated, truncated, self._info(info, chosen)

    def _refresh_legal(self) -> None:
        self._legal = self.env.legal_action_templates(self.controlled_civ, self.role)
        self.action_space = spaces.Discrete(max(1, len(self._legal)))

    def _info(self, info: Mapping[str, Any], chosen: Optional[ArenaAction] = None) -> Dict[str, Any]:
        out = dict(info)
        out["controlled_role"] = self.role
        out["objective_id"] = self.objective_id
        out["legal_actions"] = [a.to_dict() for a in self._legal]
        if chosen is not None:
            out["chosen_action"] = chosen.to_dict()
        return out


class ArenaCivTrainingEnv(gym.Env):
    """Train a high-level brain that chooses the civ's strategic style."""

    metadata = {"render_modes": []}

    def __init__(self,
                 scenario_id: str = "balanced_duel",
                 controlled_civ: int = 0,
                 opponent_style: str = "balanced",
                 objective_id: str = "score_delta",
                 max_turns: int = 30):
        super().__init__()
        self.controlled_civ = controlled_civ
        self.opponent = ScriptedArenaCivAgent(opponent_style, source="opponent_script")
        self.objective_id = objective_id
        self.env = MultiCivArenaEnv(make_arena_scenario(scenario_id, max_turns=max_turns))
        self._obs: Dict[int, Dict[str, Any]] = {}
        self.action_space = spaces.Discrete(len(STRATEGY_STYLES))
        self.observation_space = spaces.Dict({})

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        self._obs, info = self.env.reset(seed=seed, options=options)
        return self._obs[self.controlled_civ], self._info(info)

    def step(self, action):
        style = STRATEGY_STYLES[int(action) % len(STRATEGY_STYLES)]
        learner = ScriptedArenaCivAgent(style, source="learner_strategy")
        actions = {
            self.controlled_civ: learner.act(self._obs[self.controlled_civ]),
            1 - self.controlled_civ: self.opponent.act(self._obs[1 - self.controlled_civ]),
        }
        self._obs, rewards, terminated, truncated, info = self.env.step(actions)
        shaped = float(rewards[self.controlled_civ]) + _strategy_bonus(
            style, info, self.controlled_civ,
        ) + quest_step_bonus(self.objective_id, info, self.controlled_civ)
        return self._obs[self.controlled_civ], shaped, terminated, truncated, self._info(info, style)

    def _info(self, info: Mapping[str, Any], style: Optional[str] = None) -> Dict[str, Any]:
        out = dict(info)
        out["strategy_styles"] = list(STRATEGY_STYLES)
        out["objective_id"] = self.objective_id
        if style is not None:
            out["chosen_strategy"] = style
        return out


def make_arena_role_training_env(role: str, **kwargs) -> ArenaRoleTrainingEnv:
    return ArenaRoleTrainingEnv(role=role, **kwargs)


def make_arena_civ_training_env(**kwargs) -> ArenaCivTrainingEnv:
    return ArenaCivTrainingEnv(**kwargs)


def _role_bonus(role: str,
                action: ArenaAction,
                info: Mapping[str, Any],
                controlled_civ: int,
                objective_id: str = "score_delta") -> float:
    events = info.get("events") or []
    own_events = [
        e for e in events
        if e.get("civ_id") == controlled_civ and e.get("kind") == role
    ]
    if not own_events:
        return -0.05
    if role == "military":
        if objective_id == "conquest_expansion":
            if any(e.get("outcome") == "success" for e in own_events):
                return 0.9
            if action.kind in {"attack", "raid"}:
                return 0.25
            return 0.01
        if any(e.get("outcome") == "success" for e in own_events):
            return 0.4
    if role == "diplomat" and action.kind in {"trade", "offer_peace"}:
        return 0.15
    if role == "engineer" and action.kind == "settle_city":
        return 0.25
    if role == "science" and any(e.get("action") == "researched" for e in own_events):
        return 0.25
    return 0.05


def _strategy_bonus(style: str, info: Mapping[str, Any], controlled_civ: int) -> float:
    events = info.get("events") or []
    own_events = [e for e in events if e.get("civ_id") == controlled_civ]
    if style == "diplomacy" and any(e.get("kind") == "diplomacy" and e.get("action") == "trade" for e in own_events):
        return 0.2
    if style == "military" and any(e.get("kind") == "military" and e.get("action") in {"attack", "raid"} for e in own_events):
        return 0.2
    if style == "expansion" and any(e.get("kind") == "engineer" and e.get("action") == "settle_city" for e in own_events):
        return 0.2
    if style == "science" and any(e.get("kind") == "science" and e.get("action") == "researched" for e in own_events):
        return 0.2
    return 0.0
