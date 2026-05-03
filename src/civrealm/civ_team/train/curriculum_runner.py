"""Runs a PPO curriculum across role-filtered minitasks.

Workflow:
  1. Build goal-conditioned role policy.
  2. For each curriculum stage, roll out on the stage's minitasks until
     mean reward clears advance_threshold OR stage episode budget exhausted.
  3. Save checkpoint between stages.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, List, Optional

import torch

from civrealm.civ_team.envs import Curriculum, default_curriculum
from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy
from civrealm.civ_team.train.ppo import PPOConfig, PPOTrainer
from civrealm.civ_team.train.curriculum_rollout import (
    _attach_policy_to_team,
    collect_rollout_batch,
)
from civrealm.civ_team.train.curriculum_soak import (
    bounded_curriculum,
    diagnostic_custom_curriculum,
    jsonl_event_logger,
)


@dataclass
class RunReport:
    stage_name: str
    episodes: int
    mean_reward: float
    advanced: bool
    metrics: List[dict]

def run_curriculum(role: str,
                   curriculum: Optional[Curriculum] = None,
                   ppo_config: Optional[PPOConfig] = None,
                   checkpoint_dir: Optional[str] = None,
                   on_event: Optional[Callable[[dict], None]] = None,
                   policy: Optional[GoalConditionedPolicy] = None,
                   rollouts_per_update: int = 1,
                   source_policy: str = "prefer_model",
                   client_port: Optional[int] = None,
                   reset_retries: int = 3,
                   reset_backoff_seconds: float = 0.0,
                   rollout_cooldown_seconds: float = 0.0,
                   freeciv_timeouts: Optional[dict] = None,
                   continue_on_rollout_error: bool = False,
                   ) -> List[RunReport]:
    curriculum = curriculum or default_curriculum(role)
    policy = policy or GoalConditionedPolicy()
    trainer = PPOTrainer(policy, ppo_config)

    reports: List[RunReport] = []
    ckpt = Path(checkpoint_dir) if checkpoint_dir else None
    if ckpt:
        ckpt.mkdir(parents=True, exist_ok=True)

    for s_idx, stage in enumerate(curriculum.stages):
        window: Deque[float] = deque(maxlen=stage.eval_window)
        stage_metrics: List[dict] = []
        ep = 0
        while ep < stage.episodes:
            batch_start = ep
            batch = collect_rollout_batch(
                stage=stage,
                role=role,
                trainer=trainer,
                policy=policy,
                start_episode=ep,
                rollouts_per_update=rollouts_per_update,
                source_policy=source_policy,
                client_port=client_port,
                reset_retries=reset_retries,
                reset_backoff_seconds=reset_backoff_seconds,
                rollout_cooldown_seconds=rollout_cooldown_seconds,
                freeciv_timeouts=freeciv_timeouts,
                continue_on_rollout_error=continue_on_rollout_error,
                on_event=on_event,
            )
            ep = batch.next_episode
            window.extend(batch.rewards)
            if not batch.trajectories:
                continue
            policy_trajectories = [traj for traj in batch.trajectories if traj.length() > 0]
            if not policy_trajectories:
                if on_event:
                    on_event({
                        "stage": stage.name,
                        "episode": batch_start,
                        "rollouts": len(batch.trajectories),
                        "mean_reward": sum(batch.rewards) / max(len(batch.rewards), 1),
                        "steps": 0,
                        "env_steps": float(sum(traj.env_steps for traj in batch.trajectories)),
                        "recorder_fires": float(sum(traj.recorder_fires for traj in batch.trajectories)),
                        "skipped_no_policy_steps": 1.0,
                        "role": role,
                        "source_policy": source_policy,
                        "surfaces": batch.surfaces,
                        "rollout_errors": batch.rollout_errors,
                    })
                continue
            metrics = trainer.update_many(policy_trajectories)
            metrics.update({
                "stage": stage.name,
                "episode": batch_start,
                "rollouts": len(batch.trajectories),
                "rollout_errors": batch.rollout_errors,
                "mean_reward": sum(batch.rewards) / max(len(batch.rewards), 1),
            })
            stage_metrics.append(metrics)
            if on_event:
                on_event(metrics)
            if len(window) == window.maxlen and (sum(window) / len(window)) >= stage.advance_threshold:
                break
        if ckpt:
            torch.save(policy.state_dict(), ckpt / f"{role}_{stage.name}.pt")
            (ckpt / f"{role}_{stage.name}_metrics.json").write_text(
                json.dumps(stage_metrics, default=str, indent=2))

        reports.append(RunReport(
            stage_name=stage.name,
            episodes=len(stage_metrics),
            mean_reward=(sum(window) / len(window)) if window else 0.0,
            advanced=bool(window) and (sum(window) / len(window)) >= stage.advance_threshold,
            metrics=stage_metrics,
        ))
    return reports

if __name__ == "__main__":
    from civrealm.civ_team.train.curriculum_cli import main
    main()
