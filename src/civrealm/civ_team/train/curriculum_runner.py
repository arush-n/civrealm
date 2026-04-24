"""Runs a PPO curriculum across role-filtered minitasks.

Workflow:
  1. Build goal-conditioned role policy.
  2. For each curriculum stage, roll out on the stage's minitasks until
     mean reward clears advance_threshold OR stage episode budget exhausted.
  3. Save checkpoint between stages.
"""
from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, List, Optional

import torch

from civrealm.civ_team import CivTeam
from civrealm.civ_team.envs import (
    Curriculum, CurriculumStage, default_curriculum,
    RoleMinitaskEnv, MINIGAME_REGISTRY, CustomMinigameEnv,
)
from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy
from civrealm.civ_team.train.ppo import PPOConfig, PPOTrainer


@dataclass
class RunReport:
    stage_name: str
    episodes: int
    mean_reward: float
    advanced: bool
    metrics: List[dict]


def _attach_policy_to_team(role: str, policy) -> Callable[[object], CivTeam]:
    """Factory: returns a function that creates a CivTeam with `policy` in `role`."""
    def factory(_env):
        team = CivTeam()
        for r in team.roles:
            if r.name == role and hasattr(r, "policy"):
                r.policy = policy
                return team
        raise KeyError(f"role {role!r} has no .policy slot")
    return factory


def _pick_stage_env(stage: CurriculumStage, role: str):
    """Pick a random minitask or custom minigame for this rollout."""
    pool = list(stage.minitasks) + list(stage.custom)
    choice = random.choice(pool)
    if choice in MINIGAME_REGISTRY:
        return CustomMinigameEnv(MINIGAME_REGISTRY[choice])
    return RoleMinitaskEnv(role=role, minitask_type=choice, level=stage.level,
                           max_steps=stage.max_steps)


def run_curriculum(role: str,
                   curriculum: Optional[Curriculum] = None,
                   ppo_config: Optional[PPOConfig] = None,
                   checkpoint_dir: Optional[str] = None,
                   on_event: Optional[Callable[[dict], None]] = None,
                   policy: Optional[GoalConditionedPolicy] = None,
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
        for ep in range(stage.episodes):
            env = _pick_stage_env(stage, role)
            try:
                traj = trainer.collect(env, _attach_policy_to_team(role, policy),
                                        max_steps=stage.max_steps)
                mean_r = sum(traj.rewards) / max(traj.length(), 1)
                metrics = trainer.update(traj)
                metrics.update({"stage": stage.name, "episode": ep,
                                 "mean_reward": mean_r})
                stage_metrics.append(metrics)
                window.append(mean_r)
                if on_event:
                    on_event(metrics)
                if len(window) == window.maxlen and (sum(window) / len(window)) >= stage.advance_threshold:
                    break
            finally:
                env.close()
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
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="governor")
    ap.add_argument("--checkpoint-dir", default="ckpts/civ_team")
    args = ap.parse_args()
    reports = run_curriculum(
        args.role,
        checkpoint_dir=args.checkpoint_dir,
        on_event=lambda m: print(
            f"[{m.get('stage')}] ep={m.get('episode')} R={m.get('mean_reward', 0):.2f} "
            f"KL={m.get('kl', 0):.3f} ent={m.get('entropy', 0):.3f}"),
    )
    for r in reports:
        print(f"stage={r.stage_name} eps={r.episodes} R={r.mean_reward:.3f} "
              f"advanced={r.advanced}")
