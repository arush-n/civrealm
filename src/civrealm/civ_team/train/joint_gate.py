"""Promotion gate for CTDE live probe reports."""
from __future__ import annotations

from typing import Any, Dict, Mapping


def evaluate_joint_probe_gate(report: Mapping[str, Any],
                              *,
                              min_batch_group_efficiency: float = 1.0,
                              max_mean_kl: float = 5.0,
                              max_early_stop_rate: float = 0.25,
                              max_repaired_action_rate: float = 0.50,
                              min_action_accuracy: float = 0.50) -> Dict[str, Any]:
    """Return pass/fail evidence for CTDE collection health."""
    config = dict(report.get("config") or {})
    expected_roles = len(config.get("roles") or [])
    joint = dict(report.get("joint_update") or {})
    comparison = dict(report.get("comparison") or {})
    findings = []
    single_collected = bool(comparison.get("single_role_baseline_collected", True))
    active_roles = float(joint.get("active_roles", 0.0) or 0.0)
    joint_steps = int(joint.get("steps", 0) or 0)
    recorder_fires = int(joint.get("recorder_fires", 0) or 0)
    single_steps = int(comparison.get("single_role_steps", 0) or 0)
    batch_eff = float(joint.get("batch_group_efficiency", 0.0) or 0.0)
    mean_kl = float(joint.get("mean_kl", 0.0) or 0.0)
    early_stop = float(joint.get("early_stop_rate", 0.0) or 0.0)
    repaired_rate = float(
        joint.get(
            "repaired_action_rate",
            comparison.get("joint_repaired_action_rate", 0.0),
        ) or 0.0
    )
    action_accuracy = float(
        joint.get(
            "mean_action_accuracy",
            comparison.get("joint_action_accuracy", 1.0),
        ) or 0.0
    )
    if expected_roles and active_roles < expected_roles:
        findings.append("not_all_roles_active")
    if joint_steps <= 0:
        findings.append("no_joint_policy_steps")
    if recorder_fires < joint_steps:
        findings.append("recorder_fires_below_selected_steps")
    if single_steps and joint_steps < single_steps:
        findings.append("joint_steps_below_single_role_baseline")
    if batch_eff < min_batch_group_efficiency:
        findings.append("batch_group_efficiency_below_floor")
    if mean_kl > max_mean_kl:
        findings.append("mean_kl_above_ceiling")
    if early_stop > max_early_stop_rate:
        findings.append("early_stop_rate_above_ceiling")
    if repaired_rate > max_repaired_action_rate:
        findings.append("repaired_action_rate_above_ceiling")
    if action_accuracy < min_action_accuracy:
        findings.append("action_accuracy_below_floor")
    return {
        "ok": not findings,
        "findings": findings,
        "metrics": {
            "expected_roles": expected_roles,
            "active_roles": active_roles,
            "joint_steps": joint_steps,
            "single_role_steps": single_steps,
            "single_role_baseline_collected": float(single_collected),
            "recorder_fires": recorder_fires,
            "batch_group_efficiency": batch_eff,
            "mean_kl": mean_kl,
            "early_stop_rate": early_stop,
            "repaired_action_rate": repaired_rate,
            "action_accuracy": action_accuracy,
        },
        "thresholds": {
            "min_batch_group_efficiency": min_batch_group_efficiency,
            "max_mean_kl": max_mean_kl,
            "max_early_stop_rate": max_early_stop_rate,
            "max_repaired_action_rate": max_repaired_action_rate,
            "min_action_accuracy": min_action_accuracy,
        },
    }
