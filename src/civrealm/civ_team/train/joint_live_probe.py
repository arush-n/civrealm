"""Bounded live probe for CTDE collection versus single-role PPO."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from civrealm.civ_team import CivTeam
from civrealm.civ_team.envs.role_env import RoleMinitaskEnv
from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy
from civrealm.civ_team.train.joint_gate import evaluate_joint_probe_gate
from civrealm.civ_team.train.joint_probe_summary import (
    compare_joint_to_single,
    summarize_trajectories,
)
from civrealm.civ_team.train.joint_rollout import make_joint_team_factory
from civrealm.civ_team.train.joint_training import JointRoleTrainer
from civrealm.civ_team.train.ppo import PPOConfig, PPOTrainer

@dataclass(frozen=True)
class JointLiveProbeConfig:
    roles: Tuple[str, ...] = ("engineer", "governor")
    joint_minitasks: Tuple[str, ...] = (
        "development_build_city",
        "development_citytile_wonder",
    )
    single_role_minitasks: Optional[Mapping[str, str]] = None
    level: str = "easy"
    max_steps: int = 2
    repeats: int = 1
    d_model: int = 32
    target_kl: float = 10.0
    out: str = "traces/diagnostics/joint_live_probe.json"

def run_joint_live_probe(cfg: JointLiveProbeConfig) -> Dict[str, Any]:
    single_map = dict(cfg.single_role_minitasks or {
        "engineer": "development_build_city",
        "governor": "development_citytile_wonder",
    })
    joint_policies = _policies(cfg.roles, cfg.d_model)
    ppo_cfg = PPOConfig(
        rollout_steps=cfg.max_steps,
        epochs_per_update=1,
        minibatch_size=8,
        target_kl=cfg.target_kl,
    )
    trainer = JointRoleTrainer(joint_policies, ppo_cfg=ppo_cfg)
    joint_trajs = {role: [] for role in cfg.roles}
    joint_runs = []
    for minitask in cfg.joint_minitasks:
        for repeat in range(max(1, int(cfg.repeats))):
            env = RoleMinitaskEnv(
                role="team", minitask_type=minitask,
                level=cfg.level, max_steps=cfg.max_steps,
            )
            try:
                trajectories = trainer.collect(
                    env,
                    make_joint_team_factory(
                        joint_policies,
                        team_factory=lambda _env: CivTeam(source_policy="prefer_model"),
                    ),
                    max_steps=cfg.max_steps,
                )
            finally:
                env.close()
            for role in cfg.roles:
                joint_trajs[role].extend(trajectories.get(role, []))
            joint_runs.append({
                "minitask": minitask,
                "repeat": repeat,
                "roles": summarize_trajectories(trajectories),
            })
    joint_update = trainer.update(joint_trajs)
    single = _single_role_baselines(cfg, ppo_cfg, single_map)
    report = {
        "kind": "civteam.joint_live_probe.v1",
        "config": {
            "roles": list(cfg.roles),
            "joint_minitasks": list(cfg.joint_minitasks),
            "single_role_minitasks": single_map,
            "level": cfg.level,
            "max_steps": cfg.max_steps,
            "repeats": cfg.repeats,
            "d_model": cfg.d_model,
        },
        "joint_runs": joint_runs,
        "joint_summary": summarize_trajectories(joint_trajs),
        "joint_update": joint_update,
        "single_role": single,
        "comparison": compare_joint_to_single(joint_update, single),
    }
    report["gate"] = evaluate_joint_probe_gate(report)
    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report

def _policies(roles: Tuple[str, ...], d_model: int) -> Dict[str, GoalConditionedPolicy]:
    return {
        role: GoalConditionedPolicy(
            d_model=d_model,
            n_heads=2,
            n_layers=1,
            role_name=role,
        )
        for role in roles
    }

def _single_role_baselines(cfg: JointLiveProbeConfig,
                           ppo_cfg: PPOConfig,
                           minitasks: Mapping[str, str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for role in cfg.roles:
        policy = _policies((role,), cfg.d_model)[role]
        trainer = PPOTrainer(policy, ppo_cfg)
        minitask = minitasks[role]
        trajectories = []
        for _repeat in range(max(1, int(cfg.repeats))):
            env = RoleMinitaskEnv(
                role=role, minitask_type=minitask,
                level=cfg.level, max_steps=cfg.max_steps,
            )
            try:
                trajectories.append(trainer.collect(
                    env, _single_team_factory(role, policy),
                    max_steps=cfg.max_steps,
                ))
            finally:
                env.close()
        update = trainer.update_many(trajectories)
        out[role] = {
            "minitask": minitask,
            "trajectory": summarize_trajectories({role: trajectories})[role],
            "update": update,
        }
    return out
def _single_team_factory(role_name: str, policy: GoalConditionedPolicy):
    def factory(_env: Any) -> CivTeam:
        team = CivTeam(source_policy="prefer_model")
        for role in team.roles:
            if role.name == role_name and hasattr(role, "policy"):
                policy.role_name = role_name
                role.policy = policy
                return team
        raise KeyError(f"role {role_name!r} has no policy slot")
    return factory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--fail-on-gate", action="store_true")
    parser.add_argument("--level", default="easy")
    parser.add_argument("--out", default=JointLiveProbeConfig.out)
    args = parser.parse_args()
    report = run_joint_live_probe(JointLiveProbeConfig(
        max_steps=args.max_steps, repeats=args.repeats,
        level=args.level, out=args.out))
    print(json.dumps({"comparison": report["comparison"], "gate": report["gate"]}, indent=2, default=str))
    if args.fail_on_gate and not report["gate"]["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
