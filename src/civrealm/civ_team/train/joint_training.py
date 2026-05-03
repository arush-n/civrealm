"""Multi-role joint training scaffold with shared CTDE critic."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

import torch

from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy
from civrealm.civ_team.train.ctde import CentralizedTeamCritic
from civrealm.civ_team.train.joint_rollout import collect_joint_role_rollout
from civrealm.civ_team.train.ppo import PPOConfig, PPOTrainer, Trajectory


@dataclass
class JointRoleTrainConfig:
    roles: tuple[str, ...] = ("engineer", "governor", "military")
    shared_critic_hidden_dim: int = 128
    lr: Optional[float] = None


class JointRoleTrainer:
    """Coordinate several decentralized role policies with one shared critic.

    This is a MAPPO-style stepping stone: actors remain role-local, but their
    value baseline is centralized over team blackboard features. A single
    optimizer owns all role policies plus the critic to avoid duplicated Adam
    state for shared critic parameters.
    """

    def __init__(self,
                 policies: Mapping[str, GoalConditionedPolicy],
                 ppo_cfg: Optional[PPOConfig] = None,
                 joint_cfg: Optional[JointRoleTrainConfig] = None,
                 critic: Optional[CentralizedTeamCritic] = None):
        self.policies = dict(policies)
        self.ppo_cfg = ppo_cfg or PPOConfig()
        self.joint_cfg = joint_cfg or JointRoleTrainConfig(
            roles=tuple(self.policies)
        )
        self.critic = critic or CentralizedTeamCritic(
            hidden_dim=self.joint_cfg.shared_critic_hidden_dim,
        )
        params: List[torch.nn.Parameter] = list(self.critic.parameters())
        for role in self.joint_cfg.roles:
            if role in self.policies:
                params.extend(self.policies[role].parameters())
        lr = self.joint_cfg.lr if self.joint_cfg.lr is not None else self.ppo_cfg.lr
        self.optimizer = torch.optim.Adam(params, lr=lr)
        self.trainers = {
            role: PPOTrainer(
                self.policies[role],
                self.ppo_cfg,
                centralized_critic=self.critic,
                optimizer=self.optimizer,
            )
            for role in self.joint_cfg.roles
            if role in self.policies
        }

    def collect(self, env: Any, attach: Callable[[Any], Any],
                max_steps: Optional[int] = None) -> Dict[str, List[Trajectory]]:
        """Collect one shared-env rollout and split selected samples by role."""
        return collect_joint_role_rollout(
            env,
            attach,
            self.policies,
            critic=self.critic,
            max_steps=max_steps or self.ppo_cfg.rollout_steps,
        )

    def update(self, trajectories_by_role: Mapping[str, List[Trajectory]]) -> Dict[str, Any]:
        reports: Dict[str, Dict[str, float]] = {}
        total_steps = 0
        for role, trainer in self.trainers.items():
            report = trainer.update_many(list(trajectories_by_role.get(role, [])))
            reports[role] = report
            total_steps += int(report.get("steps", 0) or 0)
        active = [role for role, report in reports.items() if report.get("steps", 0) > 0]
        repaired = _sum_report(reports, "repaired_action_records")
        return {
            "roles": float(len(self.trainers)),
            "active_roles": float(len(active)),
            "steps": float(total_steps),
            "centralized_critic": 1.0,
            "mean_role_steps": float(total_steps / max(len(active), 1)),
            "env_steps": _sum_report(reports, "env_steps"),
            "recorder_fires": _sum_report(reports, "recorder_fires"),
            "repaired_action_records": repaired,
            "repaired_action_rate": float(repaired / max(total_steps, 1)),
            "mean_action_accuracy": float(1.0 - (repaired / max(total_steps, 1))),
            "tensor_policy_recording_misses": _sum_report(reports, "tensor_policy_recording_misses"),
            "tensor_policy_snapshot_misses": _sum_report(reports, "tensor_policy_snapshot_misses"),
            "total_reward": _sum_report(reports, "total_reward"),
            "mean_reward": _mean(
                report.get("mean_reward", 0.0)
                for report in reports.values()
                if report.get("steps", 0) > 0
            ),
            "mean_kl": _mean(
                report.get("kl", 0.0)
                for report in reports.values()
                if report.get("steps", 0) > 0
            ),
            "early_stop_rate": _mean(
                report.get("early_stop", 0.0)
                for report in reports.values()
                if report.get("steps", 0) > 0
            ),
            "batch_group_efficiency": _mean(
                report.get("batch_group_efficiency", 0.0)
                for report in reports.values()
                if report.get("steps", 0) > 0
            ),
            "per_role": reports,
        }


def _mean(values) -> float:
    rows = [float(value) for value in values]
    return sum(rows) / len(rows) if rows else 0.0


def _sum_report(reports: Mapping[str, Mapping[str, float]], key: str) -> float:
    return float(sum(float(report.get(key, 0.0) or 0.0) for report in reports.values()))
