"""Rollout collection helpers for role curriculum PPO training."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from civrealm.civ_team import CivTeam
from civrealm.civ_team.envs import (
    CustomMinigameEnv,
    CurriculumStage,
    MINIGAME_REGISTRY,
    RoleMinitaskEnv,
)


@dataclass
class RolloutBatch:
    trajectories: List[object] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    surfaces: List[dict] = field(default_factory=list)
    rollout_errors: int = 0
    next_episode: int = 0


def _attach_policy_to_team(role: str,
                           policy,
                           *,
                           source_policy: str = "prefer_model"
                           ) -> Callable[[object], CivTeam]:
    """Factory: returns a function that creates a CivTeam with `policy` in `role`."""
    def factory(_env):
        team = CivTeam(source_policy=source_policy)
        for r in team.roles:
            if r.name == role and hasattr(r, "policy"):
                if hasattr(policy, "role_name"):
                    policy.role_name = role
                r.policy = policy
                return team
        raise KeyError(f"role {role!r} has no .policy slot")
    return factory


def _pick_stage_env(
    stage: CurriculumStage,
    role: str,
    *,
    client_port: Optional[int] = None,
    reset_retries: int = 3,
    reset_backoff_seconds: float = 0.0,
    freeciv_timeouts: Optional[dict] = None,
):
    """Pick a random minitask or custom minigame for this rollout."""
    pool = list(stage.minitasks) + list(stage.custom)
    choice = random.choice(pool)
    if choice in MINIGAME_REGISTRY:
        return CustomMinigameEnv(MINIGAME_REGISTRY[choice])
    return RoleMinitaskEnv(role=role, minitask_type=choice, level=stage.level,
                           max_steps=stage.max_steps, client_port=client_port,
                           reset_retries=reset_retries,
                           reset_backoff_seconds=reset_backoff_seconds,
                           freeciv_timeouts=freeciv_timeouts)


def _env_surface(env) -> dict:
    spec = getattr(env, "spec", None)
    return {
        "type": type(env).__name__,
        "role": getattr(env, "role", None),
        "minitask_type": getattr(env, "minitask_type", None),
        "level": getattr(env, "level", None),
        "custom_id": getattr(spec, "id", None),
        "custom_tags": dict(getattr(spec, "tags", {}) or {}) if spec is not None else {},
    }


def collect_rollout_batch(
    *,
    stage: CurriculumStage,
    role: str,
    trainer,
    policy,
    start_episode: int,
    rollouts_per_update: int,
    source_policy: str,
    client_port: Optional[int],
    reset_retries: int,
    reset_backoff_seconds: float,
    rollout_cooldown_seconds: float,
    freeciv_timeouts: Optional[dict],
    continue_on_rollout_error: bool,
    on_event: Optional[Callable[[dict], None]],
) -> RolloutBatch:
    batch = RolloutBatch(next_episode=start_episode)
    for rollout_idx in range(max(1, int(rollouts_per_update))):
        if batch.next_episode >= stage.episodes:
            break
        env = _pick_stage_env(
            stage,
            role,
            client_port=client_port,
            reset_retries=reset_retries,
            reset_backoff_seconds=reset_backoff_seconds,
            freeciv_timeouts=freeciv_timeouts,
        )
        surface = _env_surface(env)
        try:
            _emit(on_event, {
                "event": "rollout_start",
                "stage": stage.name,
                "episode": batch.next_episode,
                "rollout_index": rollout_idx,
                "role": role,
                "source_policy": source_policy,
                "surface": surface,
            })
            traj = trainer.collect(
                env,
                _attach_policy_to_team(role, policy, source_policy=source_policy),
                max_steps=stage.max_steps,
            )
            mean_r = sum(traj.rewards) / max(traj.length(), 1)
            batch.trajectories.append(traj)
            batch.rewards.append(mean_r)
            batch.surfaces.append(surface)
            _emit(on_event, {
                "event": "rollout_done",
                "stage": stage.name,
                "episode": batch.next_episode,
                "rollout_index": rollout_idx,
                "role": role,
                "steps": traj.length(),
                "env_steps": traj.env_steps,
                "recorder_fires": traj.recorder_fires,
                "mean_reward": mean_r,
                "surface": surface,
            })
            batch.next_episode += 1
        except Exception as exc:
            batch.rollout_errors += 1
            _emit(on_event, {
                "event": "rollout_error",
                "stage": stage.name,
                "episode": batch.next_episode,
                "rollout_index": rollout_idx,
                "role": role,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "surface": surface,
            })
            if not continue_on_rollout_error:
                raise
            batch.next_episode += 1
        finally:
            try:
                env.close()
            except Exception as exc:
                _emit(on_event, {
                    "event": "rollout_close_error",
                    "stage": stage.name,
                    "episode": batch.next_episode,
                    "rollout_index": rollout_idx,
                    "role": role,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "surface": surface,
                })
            if rollout_cooldown_seconds > 0 and batch.next_episode < stage.episodes:
                time.sleep(rollout_cooldown_seconds)
    return batch


def _emit(on_event: Optional[Callable[[dict], None]], event: dict) -> None:
    if on_event:
        on_event(event)
