"""Low-compute trainer for arena tensor executors.

This is not the final neural PPO path. It is a fast, deterministic bridge:
train one executor role in the small arena under an explicit quest reward, then
use the learned action preferences as a sanity baseline before spending Freeciv
or GPU compute.
"""
from __future__ import annotations

import json
import random
import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from civrealm.civ_team.envs.civ_arena_training import ArenaRoleTrainingEnv
from civrealm.civ_team.envs.civ_arena import (
    ArenaAction,
    MultiCivArenaEnv,
    ScriptedArenaCivAgent,
    make_arena_scenario,
)
from civrealm.civ_team.envs.quests import evaluate_arena_quest


StateKey = Tuple[str, str, int, int, int, int]
ActionKey = Tuple[str, str]


@dataclass
class ArenaExecutorTrainConfig:
    role: str = "engineer"
    scenario_id: str = "settler_race"
    objective_id: str = "peaceful_expansion"
    teammate_style: str = "balanced"
    opponent_style: str = "balanced"
    episodes: int = 32
    max_turns: int = 10
    alpha: float = 0.45
    gamma: float = 0.90
    epsilon: float = 0.25
    seed: int = 7


@dataclass
class TabularArenaExecutorPolicy:
    role: str
    objective_id: str
    q: Dict[Tuple[StateKey, ActionKey], float] = field(default_factory=dict)

    def choose(self,
               observation: Mapping[str, Any],
               legal_actions: Sequence[Mapping[str, Any]],
               *,
               rng: Optional[random.Random] = None,
               epsilon: float = 0.0) -> int:
        if not legal_actions:
            return 0
        rng = rng or random.Random(0)
        if epsilon > 0.0 and rng.random() < epsilon:
            return rng.randrange(len(legal_actions))
        state = state_key(observation, self.objective_id)
        scored = [
            (self.q.get((state, action_key(action)), 0.0), i)
            for i, action in enumerate(legal_actions)
        ]
        return max(scored, key=lambda item: (item[0], -item[1]))[1]

    def update(self,
               observation: Mapping[str, Any],
               action: Mapping[str, Any],
               reward: float,
               next_observation: Mapping[str, Any],
               next_legal: Sequence[Mapping[str, Any]],
               done: bool,
               *,
               alpha: float,
               gamma: float) -> None:
        state = state_key(observation, self.objective_id)
        action_id = action_key(action)
        old = self.q.get((state, action_id), 0.0)
        next_state = state_key(next_observation, self.objective_id)
        future = 0.0 if done else max(
            (
                self.q.get((next_state, action_key(next_action)), 0.0)
                for next_action in next_legal
            ),
            default=0.0,
        )
        self.q[(state, action_id)] = old + alpha * (float(reward) + gamma * future - old)

    def to_dict(self) -> Dict[str, Any]:
        rows = []
        for (state, action), value in sorted(self.q.items(), key=lambda item: str(item[0])):
            rows.append({"state": list(state), "action": list(action), "q": value})
        return {
            "kind": "civteam.tabular_arena_executor.v1",
            "role": self.role,
            "objective_id": self.objective_id,
            "q_rows": rows,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TabularArenaExecutorPolicy":
        policy = cls(
            role=str(data.get("role") or "engineer"),
            objective_id=str(data.get("objective_id") or "score_delta"),
        )
        for row in data.get("q_rows") or []:
            state = tuple(row.get("state") or ())
            action = tuple(row.get("action") or ())
            if len(state) == 6 and len(action) == 2:
                policy.q[(state, action)] = float(row.get("q", 0.0) or 0.0)
        return policy


def train_arena_executor(cfg: ArenaExecutorTrainConfig) -> Dict[str, Any]:
    rng = random.Random(cfg.seed)
    policy = TabularArenaExecutorPolicy(cfg.role, cfg.objective_id)
    episode_returns = []
    action_counts: Dict[str, int] = {}
    for _episode in range(max(1, int(cfg.episodes))):
        env = _env(cfg)
        obs, info = env.reset()
        total = 0.0
        done = False
        while not done:
            legal = info.get("legal_actions", [])
            index = policy.choose(obs, legal, rng=rng, epsilon=cfg.epsilon)
            action = legal[index] if legal else {}
            next_obs, reward, terminated, truncated, next_info = env.step(index)
            done = bool(terminated or truncated)
            policy.update(
                obs,
                action,
                reward,
                next_obs,
                next_info.get("legal_actions", []),
                done,
                alpha=cfg.alpha,
                gamma=cfg.gamma,
            )
            total += float(reward)
            action_name = str(action.get("kind", "unknown"))
            action_counts[action_name] = action_counts.get(action_name, 0) + 1
            obs, info = next_obs, next_info
        episode_returns.append(total)
    evaluation = evaluate_arena_executor(policy, cfg, episodes=4)
    full_civ_evaluation = evaluate_arena_executor_in_civ(policy, cfg, episodes=4)
    return {
        "kind": "civteam.arena_executor_training_report.v1",
        "config": cfg.__dict__,
        "episode_returns": episode_returns,
        "mean_return": sum(episode_returns) / len(episode_returns),
        "action_counts": action_counts,
        "policy": policy.to_dict(),
        "evaluation": evaluation,
        "full_civ_evaluation": full_civ_evaluation,
        "ok": bool(policy.q) and evaluation["episodes"] > 0,
    }


def evaluate_arena_executor(policy: TabularArenaExecutorPolicy,
                            cfg: ArenaExecutorTrainConfig,
                            *,
                            episodes: int = 4) -> Dict[str, Any]:
    returns = []
    chosen: Dict[str, int] = {}
    for _episode in range(max(1, int(episodes))):
        env = _env(cfg)
        obs, info = env.reset()
        done = False
        total = 0.0
        while not done:
            legal = info.get("legal_actions", [])
            index = policy.choose(obs, legal)
            action = legal[index] if legal else {}
            obs, reward, terminated, truncated, info = env.step(index)
            total += float(reward)
            name = str(action.get("kind", "unknown"))
            chosen[name] = chosen.get(name, 0) + 1
            done = bool(terminated or truncated)
        returns.append(total)
    return {
        "episodes": len(returns),
        "mean_return": sum(returns) / len(returns),
        "action_counts": chosen,
    }


def evaluate_arena_executor_in_civ(policy: TabularArenaExecutorPolicy,
                                   cfg: ArenaExecutorTrainConfig,
                                   *,
                                   episodes: int = 4) -> Dict[str, Any]:
    """Evaluate one learned role inside a full scripted civilization."""

    learned_rewards = []
    baseline_rewards = []
    learned_actions: Dict[str, int] = {}
    baseline_actions: Dict[str, int] = {}
    for episode in range(max(1, int(episodes))):
        learned = _rollout_full_civ(
            cfg,
            policy=policy,
            seed=cfg.seed + episode,
            action_counts=learned_actions,
        )
        baseline = _rollout_full_civ(
            cfg,
            policy=None,
            seed=cfg.seed + episode,
            action_counts=baseline_actions,
        )
        learned_rewards.append(float(learned["quest"]["reward"]))
        baseline_rewards.append(float(baseline["quest"]["reward"]))
    learned_mean = sum(learned_rewards) / max(len(learned_rewards), 1)
    baseline_mean = sum(baseline_rewards) / max(len(baseline_rewards), 1)
    return {
        "episodes": len(learned_rewards),
        "learned_mean_quest_reward": learned_mean,
        "baseline_mean_quest_reward": baseline_mean,
        "quest_reward_delta": learned_mean - baseline_mean,
        "learned_action_counts": learned_actions,
        "baseline_action_counts": baseline_actions,
    }


def state_key(observation: Mapping[str, Any], objective_id: str) -> StateKey:
    own = observation.get("self") or {}
    opponents = observation.get("opponents") or {}
    strongest = max(
        (o for o in opponents.values() if isinstance(o, Mapping)),
        key=lambda row: (_bucket(row.get("military"), 2.0), _bucket(row.get("cities"), 1.0)),
        default={},
    )
    return (
        str(objective_id),
        str(observation.get("turn", 0)),
        _bucket(own.get("cities"), 1.0),
        _bucket(own.get("settlers"), 1.0),
        _bucket(own.get("military"), 1.5),
        _bucket(strongest.get("military"), 1.5),
    )


def action_key(action: Mapping[str, Any]) -> ActionKey:
    return (str(action.get("kind", "")), str(action.get("value", "")))


def _rollout_full_civ(cfg: ArenaExecutorTrainConfig,
                      *,
                      policy: Optional[TabularArenaExecutorPolicy],
                      seed: int,
                      action_counts: Dict[str, int]) -> Dict[str, Any]:
    env = MultiCivArenaEnv(make_arena_scenario(cfg.scenario_id, max_turns=cfg.max_turns))
    observations, _info = env.reset(seed=seed)
    first = observations[0]
    controlled_script = ScriptedArenaCivAgent(cfg.teammate_style, source="arena_baseline")
    opponent = ScriptedArenaCivAgent(cfg.opponent_style, source="arena_opponent")
    done = False
    while not done:
        controlled = controlled_script.act(observations[0])
        if policy is not None:
            controlled = _replace_role_action(env, observations[0], controlled, policy)
        for action in controlled:
            if action.role == cfg.role:
                action_counts[action.kind] = action_counts.get(action.kind, 0) + 1
        observations, _rewards, terminated, truncated, _info = env.step({
            0: controlled,
            1: opponent.act(observations[1]),
        })
        done = bool(terminated or truncated)
    metrics = _arena_metrics(env)
    quest = evaluate_arena_quest(
        metrics,
        env.ledger,
        first,
        controlled_civ=0,
        objective_id=cfg.objective_id,
    )
    return {"metrics": metrics, "quest": quest}


def _replace_role_action(env: MultiCivArenaEnv,
                         observation: Mapping[str, Any],
                         actions: Sequence[ArenaAction],
                         policy: TabularArenaExecutorPolicy) -> list[ArenaAction]:
    legal = env.legal_action_templates(0, policy.role)
    if not legal:
        return list(actions)
    legal_dicts = [action.to_dict() for action in legal]
    index = policy.choose(observation, legal_dicts)
    chosen = legal[index]
    chosen = ArenaAction(
        role=chosen.role,
        kind=chosen.kind,
        target_civ=chosen.target_civ,
        value=chosen.value,
        params=dict(chosen.params),
        source="arena_executor_policy",
    )
    return [action for action in actions if action.role != policy.role] + [chosen]


def _arena_metrics(env: MultiCivArenaEnv) -> Dict[str, Any]:
    return {
        "final_civs": {str(cid): civ.public_view() for cid, civ in env.civs.items()},
        "final_scores": {
            str(cid): civ.score(env._relations_for(cid))
            for cid, civ in env.civs.items()
        },
        "relations": {
            f"{a}:{b}": value
            for (a, b), value in env.relations.items()
        },
    }


def write_training_report(path: str | Path, report: Mapping[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


def _env(cfg: ArenaExecutorTrainConfig) -> ArenaRoleTrainingEnv:
    return ArenaRoleTrainingEnv(
        role=cfg.role,
        scenario_id=cfg.scenario_id,
        teammate_style=cfg.teammate_style,
        opponent_style=cfg.opponent_style,
        objective_id=cfg.objective_id,
        max_turns=cfg.max_turns,
    )


def _bucket(value: Any, scale: float) -> int:
    try:
        return int(float(value) / scale)
    except (TypeError, ValueError):
        return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", default="engineer")
    parser.add_argument("--scenario-id", default="settler_race")
    parser.add_argument("--objective-id", default="peaceful_expansion")
    parser.add_argument("--teammate-style", default="balanced")
    parser.add_argument("--opponent-style", default="balanced")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--out", default="traces/training/arena_executor_training.json")
    args = parser.parse_args()
    report = train_arena_executor(ArenaExecutorTrainConfig(
        role=args.role,
        scenario_id=args.scenario_id,
        objective_id=args.objective_id,
        teammate_style=args.teammate_style,
        opponent_style=args.opponent_style,
        episodes=args.episodes,
        max_turns=args.turns,
    ))
    write_training_report(args.out, report)
    print(json.dumps(report, indent=2, default=str))
    if not report["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
