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
from civrealm.civ_team.train.team_factory import make_team_factory


@dataclass
class RunReport:
    stage_name: str
    episodes: int
    mean_reward: float
    advanced: bool
    metrics: List[dict]


def _scenario_metric(stage, last_info, first_info, last_obs, first_obs,
                      cumulative_reward: float, obj_done: bool) -> float:
    """Derive the per-stage scenario metric from observables we KNOW exist.

    role -> source:
      governor/engineer/naval -> delta(final_cities, first_cities)
      military -> cumulative reward (proxy for kills - losses given the
                  battle minitask reward shaping)
      science  -> delta(known_techs)
      diplomat -> 1.0 if obj_done else 0.0
    """
    from civrealm.civ_team.state_summary import count_entities
    field = (stage.scenario_metric_field or "").lower()
    if field in ("final_cities", "cities", "cities_built"):
        a = count_entities(first_info, first_obs, "city")
        b = count_entities(last_info, last_obs, "city")
        return float(b - a)
    if field in ("enemy_units_killed", "kills"):
        return float(cumulative_reward)
    if field in ("tech_progress", "techs"):
        def _ntechs(info):
            t = ((info or {}).get("llm_info") or {}).get("tech") or {}
            k = t.get("known") or t.get("researched") or []
            return len(k) if hasattr(k, "__len__") else 0
        return float(_ntechs(last_info) - _ntechs(first_info))
    if field in ("success_rate", "objective", "objective_completed"):
        return 1.0 if obj_done else 0.0
    return float(cumulative_reward)


def _drain_arbiter_to_replay(env, traj, trainer, rewards, *, replay_dir: str,
                              scenario: str, episode_reward: float,
                              k: int, gamma: float) -> None:
    """If the rollout's CivTeam holds a LearnedArbiter, label and persist its log.

    Tries env._team / env.team / traj.team / trainer._last_team in that order
    so this works for both RoleMinitaskEnv (which sets _team) and
    CustomMinigameEnv (which doesn't).
    """
    team = (getattr(env, "_team", None) or getattr(env, "team", None)
             or getattr(traj, "team", None)
             or getattr(trainer, "_last_team", None))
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


def _attach_policy_to_team(role: str, policy,
                            *, use_learned_arbiter: bool = False,
                            profile_id: Optional[str] = None,
                            ) -> Callable[[object], CivTeam]:
    """Backward-compat shim around `make_team_factory`."""
    return make_team_factory(
        role, policy,
        use_learned_arbiter=use_learned_arbiter,
        profile_id=profile_id,
    )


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
                   arbiter_replay_dir: Optional[str] = None,
                   arbiter_label_k: int = 10,
                   arbiter_label_gamma: float = 0.95,
                   ) -> List[RunReport]:
    curriculum = curriculum or default_curriculum(role)
    policy = policy or GoalConditionedPolicy()
    trainer = PPOTrainer(policy, ppo_config)

    reports: List[RunReport] = []
    ckpt = Path(checkpoint_dir) if checkpoint_dir else None
    if ckpt:
        ckpt.mkdir(parents=True, exist_ok=True)

    for s_idx, stage in enumerate(curriculum.stages):
        window: Deque[dict] = deque(maxlen=stage.eval_window)
        stage_metrics: List[dict] = []
        # Build factory once per stage; choose profile if a custom minigame is
        # the stage's first pick. (Per-rollout pick happens in _pick_stage_env;
        # we still pass the profile_id when the stage is a custom drill.)
        profile_id = (stage.custom or [None])[0] if stage.custom else None
        factory = make_team_factory(
            role, policy,
            use_learned_arbiter=arbiter_replay_dir is not None,
            profile_id=profile_id,
        )
        for ep in range(stage.episodes):
            env = _pick_stage_env(stage, role)
            try:
                traj = trainer.collect(env, factory,
                                        max_steps=stage.max_steps)
                mean_r = sum(traj.rewards) / max(traj.length(), 1)
                metrics = trainer.update(traj)
                # Map info["minitask"] (schema: status, success in {1,0,-1},
                # plus task-specific metrics dict) to gate signals.
                last_info = traj.steps[-1].info if traj.steps else {}
                first_info = traj.steps[0].info if traj.steps else {}
                mt = (last_info or {}).get("minitask") or {}
                success_raw = mt.get("success", -1)
                obj_done = (success_raw == 1) or (success_raw is True)
                # Survived if not explicitly failed AND we still have cities.
                from civrealm.civ_team.state_summary import count_entities
                final_cities = count_entities(
                    last_info, traj.steps[-1].obs if traj.steps else None, "city")
                first_cities = count_entities(
                    first_info, traj.steps[0].obs if traj.steps else None, "city")
                survived = (success_raw != 0) and (final_cities > 0)
                scen_metric = _scenario_metric(
                    stage, last_info, first_info,
                    last_obs=traj.steps[-1].obs if traj.steps else None,
                    first_obs=traj.steps[0].obs if traj.steps else None,
                    cumulative_reward=sum(traj.rewards),
                    obj_done=obj_done,
                )
                # mini_score increments per step; cumulative reward is its
                # closest proxy when the env doesn't emit score_delta directly.
                score_delta = float(mt.get("mini_score", sum(traj.rewards)) or 0.0)
                metrics.update({
                    "stage": stage.name, "episode": ep,
                    "mean_reward": mean_r,
                    "steps": traj.length(),
                    "survived": survived,
                    "objective_completed": obj_done,
                    "score_delta": score_delta,
                    "final_cities": final_cities,
                    "first_cities": first_cities,
                    "scenario_metric": scen_metric,
                })
                stage_metrics.append(metrics)
                window.append(metrics)
                if on_event:
                    on_event(metrics)
                # Drain arbiter candidate log if a LearnedArbiter was in use.
                if arbiter_replay_dir is not None:
                    _drain_arbiter_to_replay(
                        env, traj, trainer, traj.rewards,
                        replay_dir=arbiter_replay_dir,
                        scenario=stage.name,
                        episode_reward=mean_r * traj.length(),
                        k=arbiter_label_k, gamma=arbiter_label_gamma,
                    )
                if stage.is_advanced(list(window)):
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
