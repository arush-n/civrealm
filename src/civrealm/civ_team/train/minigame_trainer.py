"""Train one role's GoalConditionedPolicy on a specific custom minigame.

Difference from `curriculum_runner`: this targets a single MinigameSpec instead
of walking the full role curriculum. Use it for fast iteration on a new minigame
or for sharpening a role on a known weakness before mixing it back in.

Usage:
    python -m civrealm.civ_team.train.minigame_trainer \
        --minigame coalition_defense_v1 --role military --episodes 64
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch

from civrealm.civ_team import CivTeam
from civrealm.civ_team.envs import (
    CustomMinigameEnv, MINIGAME_REGISTRY, MinigameSpec,
)
from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy
from civrealm.civ_team.train.ppo import PPOConfig, PPOTrainer
from civrealm.civ_team.train.team_factory import make_team_factory


@dataclass
class MinigameReport:
    minigame_id: str
    role: str
    episodes: int
    mean_reward: float
    last_reward: float
    metrics: List[dict]


def _drain_to_replay(traj, trainer, rewards, *, replay_dir: str,
                      scenario: str, episode_reward: float,
                      k: int, gamma: float) -> None:
    team = getattr(traj, "team", None) or getattr(trainer, "_last_team", None)
    if team is None:
        return
    arbiter = getattr(team, "arbiter", None)
    if arbiter is None or not hasattr(arbiter, "last_step_log"):
        return
    from civrealm.civ_team.coord.outcome_labeler import drain_arbiter
    from civrealm.civ_team.coord.replay_buffer import save_shard
    rows = drain_arbiter(arbiter, rewards, k=k, gamma=gamma)
    if rows:
        save_shard(rows, replay_dir,
                    scenario=scenario, episode_reward=episode_reward)


def train_on_minigame(minigame_id: str,
                      role: str,
                      episodes: int = 32,
                      ppo_config: Optional[PPOConfig] = None,
                      checkpoint_path: Optional[str] = None,
                      policy: Optional[GoalConditionedPolicy] = None,
                      use_profile: bool = True,
                      use_critic: bool = False,
                      arbiter_replay_dir: Optional[str] = None,
                      arbiter_label_k: int = 10,
                      arbiter_label_gamma: float = 0.95,
                      on_event=None) -> MinigameReport:
    if minigame_id not in MINIGAME_REGISTRY:
        raise KeyError(f"unknown minigame {minigame_id!r}; "
                        f"available: {list(MINIGAME_REGISTRY)}")
    spec: MinigameSpec = MINIGAME_REGISTRY[minigame_id]

    # Default policy depends on whether we use the minigame profile:
    # profile path -> MinigamePolicyHead (channel-aware);
    # plain path  -> GoalConditionedPolicy.
    if policy is None:
        if use_profile:
            try:
                from civrealm.civ_team.minigames import PROFILES
                policy = PROFILES[minigame_id].build_policy()
            except Exception:
                policy = GoalConditionedPolicy()
        else:
            policy = GoalConditionedPolicy()

    trainer = PPOTrainer(policy, ppo_config)
    metrics: List[dict] = []
    rewards: List[float] = []
    factory = make_team_factory(
        role, policy,
        use_learned_arbiter=arbiter_replay_dir is not None,
        use_critic=use_critic,
        profile_id=minigame_id if use_profile else None,
    )

    for ep in range(episodes):
        env = CustomMinigameEnv(spec)
        try:
            traj = trainer.collect(env, factory,
                                    max_steps=spec.max_steps)
            mean_r = sum(traj.rewards) / max(traj.length(), 1)
            update = trainer.update(traj)
            update.update({"minigame": minigame_id, "role": role,
                            "episode": ep, "mean_reward": mean_r})
            metrics.append(update)
            rewards.append(mean_r)
            if on_event:
                on_event(update)
            if arbiter_replay_dir is not None:
                _drain_to_replay(
                    traj, trainer, traj.rewards,
                    replay_dir=arbiter_replay_dir,
                    scenario=minigame_id,
                    episode_reward=mean_r * traj.length(),
                    k=arbiter_label_k, gamma=arbiter_label_gamma,
                )
        finally:
            env.close()

    if checkpoint_path:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(policy.state_dict(), path)

    return MinigameReport(
        minigame_id=minigame_id, role=role,
        episodes=len(metrics),
        mean_reward=sum(rewards) / max(len(rewards), 1),
        last_reward=rewards[-1] if rewards else 0.0,
        metrics=metrics,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minigame", required=True,
                    help=f"id from MINIGAME_REGISTRY ({list(MINIGAME_REGISTRY)})")
    ap.add_argument("--role", required=True,
                    help="role whose policy to train (military|engineer|governor|...)")
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--checkpoint", default=None,
                    help="path to save policy state_dict (.pt)")
    ap.add_argument("--arbiter-replay-dir", default=None,
                    help="if set, drain LearnedArbiter logs to this dir each episode")
    args = ap.parse_args()

    report = train_on_minigame(
        args.minigame, args.role, episodes=args.episodes,
        checkpoint_path=args.checkpoint,
        arbiter_replay_dir=args.arbiter_replay_dir,
        on_event=lambda m: print(
            f"[{m['minigame']}/{m['role']}] ep={m['episode']} "
            f"R={m['mean_reward']:.3f} KL={m.get('kl', 0):.3f} "
            f"ent={m.get('entropy', 0):.3f}"),
    )
    print(json.dumps({
        "minigame": report.minigame_id,
        "role": report.role,
        "episodes": report.episodes,
        "mean_reward": report.mean_reward,
        "last_reward": report.last_reward,
    }, indent=2))


if __name__ == "__main__":
    main()
