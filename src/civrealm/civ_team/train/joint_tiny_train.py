"""Tiny gated CTDE training run that saves only evidence-backed checkpoints."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

from civrealm.civ_team import CivTeam
from civrealm.civ_team.envs.role_env import RoleMinitaskEnv
from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy
from civrealm.civ_team.train.joint_gate import evaluate_joint_probe_gate
from civrealm.civ_team.train.joint_probe_summary import summarize_trajectories
from civrealm.civ_team.train.joint_rollout import make_joint_team_factory
from civrealm.civ_team.train.joint_training import JointRoleTrainer
from civrealm.civ_team.train.ppo import PPOConfig, Trajectory


@dataclass(frozen=True)
class JointTinyTrainConfig:
    roles: Tuple[str, ...] = ("engineer", "governor")
    minitasks: Tuple[str, ...] = ("development_build_city", "development_citytile_wonder")
    level: str = "easy"
    max_steps: int = 4
    repeats: int = 2
    d_model: int = 32
    target_kl: float = 10.0
    checkpoint_dir: str = "ckpts/civ_team/ctde_probe"
    out: str = "traces/diagnostics/joint_tiny_train.json"


def run_joint_tiny_training(cfg: JointTinyTrainConfig) -> Dict[str, Any]:
    policies = _policies(cfg.roles, cfg.d_model)
    ppo_cfg = PPOConfig(
        rollout_steps=cfg.max_steps,
        epochs_per_update=1,
        minibatch_size=8,
        target_kl=cfg.target_kl,
    )
    trainer = JointRoleTrainer(policies, ppo_cfg=ppo_cfg)
    trajectories = _collect_live(trainer, policies, cfg)
    summary = summarize_trajectories(trajectories)
    pre_gate = _collection_gate(cfg, summary)
    update = {}
    post_gate = {"ok": False, "findings": ["pre_gate_failed"]}
    saved = []
    if pre_gate["ok"]:
        update = trainer.update(trajectories)
        post_gate = evaluate_joint_probe_gate(_gate_report(cfg, summary, update))
        if post_gate["ok"]:
            saved = _save_checkpoint(cfg, policies, trainer, pre_gate, post_gate)
    report = {
        "kind": "civteam.joint_tiny_train.v1",
        "config": _config_dict(cfg),
        "summary": summary,
        "comparison": _gate_report(cfg, summary, update)["comparison"],
        "pre_gate": pre_gate,
        "update": update,
        "post_gate": post_gate,
        "checkpoint_paths": saved,
    }
    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def _policies(roles: Tuple[str, ...], d_model: int) -> Dict[str, GoalConditionedPolicy]:
    return {
        role: GoalConditionedPolicy(d_model=d_model, n_heads=2, n_layers=1, role_name=role)
        for role in roles
    }


def _collect_live(trainer: JointRoleTrainer,
                  policies: Mapping[str, GoalConditionedPolicy],
                  cfg: JointTinyTrainConfig) -> Dict[str, list[Trajectory]]:
    out = {role: [] for role in cfg.roles}
    for minitask in cfg.minitasks:
        for _repeat in range(max(1, int(cfg.repeats))):
            env = RoleMinitaskEnv(
                role="team", minitask_type=minitask,
                level=cfg.level, max_steps=cfg.max_steps,
            )
            try:
                batch = trainer.collect(
                    env,
                    make_joint_team_factory(
                        policies,
                        team_factory=lambda _env: CivTeam(source_policy="prefer_model"),
                    ),
                    max_steps=cfg.max_steps,
                )
            finally:
                env.close()
            for role in cfg.roles:
                out[role].extend(batch.get(role, []))
    return out


def _collection_gate(cfg: JointTinyTrainConfig,
                     summary: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    steps = sum(int(row.get("steps", 0) or 0) for row in summary.values())
    fires = sum(int(row.get("recorder_fires", 0) or 0) for row in summary.values())
    active = sum(1 for row in summary.values() if int(row.get("steps", 0) or 0) > 0)
    update = {
        "active_roles": float(active),
        "steps": float(steps),
        "recorder_fires": float(fires),
        "batch_group_efficiency": 1.0,
        "mean_kl": 0.0,
        "early_stop_rate": 0.0,
    }
    return evaluate_joint_probe_gate(_gate_report(cfg, summary, update))


def _gate_report(cfg: JointTinyTrainConfig,
                 summary: Mapping[str, Mapping[str, Any]],
                 update: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "config": _config_dict(cfg),
        "joint_summary": dict(summary),
        "joint_update": dict(update),
        "comparison": {
            "single_role_steps": None,
            "single_role_baseline_collected": False,
            "comparison_note": (
                "joint_tiny_train is a fast CTDE smoke and does not run the "
                "single-role baseline; use joint_live_probe for that comparison"
            ),
        },
    }


def _save_checkpoint(cfg: JointTinyTrainConfig,
                     policies: Mapping[str, GoalConditionedPolicy],
                     trainer: JointRoleTrainer,
                     pre_gate: Mapping[str, Any],
                     post_gate: Mapping[str, Any]) -> list[str]:
    ckpt = Path(cfg.checkpoint_dir)
    ckpt.mkdir(parents=True, exist_ok=True)
    paths = []
    for role, policy in policies.items():
        path = ckpt / f"{role}_ctde_probe.pt"
        torch.save(policy.state_dict(), path)
        paths.append(path.as_posix())
    critic_path = ckpt / "centralized_critic_ctde_probe.pt"
    torch.save(trainer.critic.state_dict(), critic_path)
    paths.append(critic_path.as_posix())
    manifest = ckpt / "manifest.json"
    manifest.write_text(json.dumps({
        "config": _config_dict(cfg),
        "pre_gate": pre_gate,
        "post_gate": post_gate,
        "paths": paths,
    }, indent=2, default=str), encoding="utf-8")
    paths.append(manifest.as_posix())
    return paths


def _config_dict(cfg: JointTinyTrainConfig) -> Dict[str, Any]:
    return {
        "roles": list(cfg.roles),
        "minitasks": list(cfg.minitasks),
        "level": cfg.level,
        "max_steps": cfg.max_steps,
        "repeats": cfg.repeats,
        "d_model": cfg.d_model,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--checkpoint-dir", default=JointTinyTrainConfig.checkpoint_dir)
    parser.add_argument("--out", default=JointTinyTrainConfig.out)
    parser.add_argument("--fail-on-gate", action="store_true")
    args = parser.parse_args()
    report = run_joint_tiny_training(JointTinyTrainConfig(
        max_steps=args.max_steps, repeats=args.repeats,
        checkpoint_dir=args.checkpoint_dir, out=args.out))
    print(json.dumps({"pre_gate": report["pre_gate"], "post_gate": report["post_gate"]}, indent=2))
    if args.fail_on_gate and not (report["pre_gate"]["ok"] and report["post_gate"]["ok"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
