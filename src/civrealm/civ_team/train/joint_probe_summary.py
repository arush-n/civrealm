"""Shared reporting helpers for CTDE/joint-rollout probes."""
from __future__ import annotations

from typing import Any, Dict, Mapping


def summarize_trajectories(trajectories: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for role, value in trajectories.items():
        rows = value if isinstance(value, list) else [value]
        steps = sum(traj.length() for traj in rows)
        total_return = sum(sum(traj.rewards) for traj in rows)
        repaired = sum(traj.repaired_action_records for traj in rows)
        repaired_rate = repaired / max(steps, 1)
        out[role] = {
            "trajectories": len(rows),
            "episodes": len(rows),
            "steps": steps,
            "env_steps": sum(traj.env_steps for traj in rows),
            "recorder_fires": sum(traj.recorder_fires for traj in rows),
            "reward": total_return,
            "total_return": total_return,
            "mean_return": total_return / max(len(rows), 1),
            "repaired_action_records": repaired,
            "repaired_action_rate": repaired_rate,
            "action_accuracy": 1.0 - repaired_rate,
            "tensor_policy_recording_misses": sum(
                traj.tensor_policy_recording_misses for traj in rows
            ),
            "tensor_policy_snapshot_misses": sum(
                traj.tensor_policy_snapshot_misses for traj in rows
            ),
        }
    return out


def compare_joint_to_single(joint_update: Mapping[str, Any],
                            single: Mapping[str, Any]) -> Dict[str, Any]:
    single_steps = sum(
        int(row.get("update", {}).get("steps", 0) or 0)
        for row in single.values()
    )
    single_fires = sum(
        int(row.get("trajectory", {}).get("recorder_fires", 0) or 0)
        for row in single.values()
    )
    single_return = sum(
        float(row.get("trajectory", {}).get("total_return", 0.0) or 0.0)
        for row in single.values()
    )
    joint_repaired = float(joint_update.get("repaired_action_records", 0.0) or 0.0)
    joint_steps = int(joint_update.get("steps", 0) or 0)
    joint_return = float(joint_update.get("total_reward", 0.0) or 0.0)
    repaired_rate = float(joint_repaired / max(joint_steps, 1))
    return {
        "joint_steps": joint_steps,
        "single_role_steps": single_steps,
        "joint_active_roles": float(joint_update.get("active_roles", 0.0) or 0.0),
        "single_role_recorder_fires": single_fires,
        "joint_total_return": joint_return,
        "single_role_total_return": single_return,
        "return_delta": joint_return - single_return,
        "joint_repaired_action_records": joint_repaired,
        "joint_repaired_action_rate": repaired_rate,
        "joint_action_accuracy": 1.0 - repaired_rate,
        "joint_mean_action_accuracy": float(
            joint_update.get("mean_action_accuracy", 0.0) or 0.0
        ),
        "joint_batch_group_efficiency": float(
            joint_update.get("batch_group_efficiency", 0.0) or 0.0
        ),
    }
