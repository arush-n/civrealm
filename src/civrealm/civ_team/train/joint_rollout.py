"""Shared-env rollout collection for CTDE role training."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional

import torch

from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy
from civrealm.civ_team.nn.goal_features import encode_goal
from civrealm.civ_team.nn.recording import policy_recording
from civrealm.civ_team.train.ctde import CentralizedTeamCritic
from civrealm.civ_team.train.ppo import Trajectory, _selected_snapshot


def attach_policies_to_team(team: Any,
                            policies: Mapping[str, GoalConditionedPolicy]) -> Any:
    """Install role policies into a CivTeam-like object by matching role names."""
    attached = set()
    for role in getattr(team, "roles", []):
        policy = policies.get(getattr(role, "name", ""))
        if policy is None or not hasattr(role, "policy"):
            continue
        if hasattr(policy, "role_name"):
            policy.role_name = str(role.name)
        role.policy = policy
        attached.add(str(role.name))
    missing = sorted(set(policies) - attached)
    if missing:
        raise KeyError(f"team has no policy slots for roles: {missing}")
    return team


def make_joint_team_factory(
    policies: Mapping[str, GoalConditionedPolicy],
    team_factory: Optional[Callable[[Any], Any]] = None,
) -> Callable[[Any], Any]:
    """Return an attach callback compatible with joint rollout collectors."""
    def factory(env: Any) -> Any:
        if team_factory is None:
            from civrealm.civ_team import CivTeam
            team = CivTeam()
        else:
            team = team_factory(env)
        return attach_policies_to_team(team, policies)
    return factory


def collect_joint_role_rollout(
    env: Any,
    attach: Callable[[Any], Any],
    policies: Mapping[str, GoalConditionedPolicy],
    *,
    critic: Optional[CentralizedTeamCritic] = None,
    max_steps: int = 1024,
) -> Dict[str, List[Trajectory]]:
    """Collect selected policy samples from one shared multi-role team rollout."""
    obs, info = env.reset()
    team = attach(env)
    trajectories = {role: Trajectory() for role in policies}
    pending = {role: 0.0 for role in policies}
    buffer: List[Dict[str, Any]] = []

    def record_snapshot(snapshot: Dict[str, Any]) -> None:
        role = str(snapshot.get("role_name") or "")
        if role in trajectories:
            trajectories[role].recorder_fires += 1
        buffer.append(snapshot)

    with policy_recording(record_snapshot):
        for _ in range(max_steps):
            buffer.clear()
            before_trace_len = len(getattr(team.blackboard, "interaction_trace", []))
            action = team.act(obs, info)
            interaction = _selected_interaction(team, before_trace_len)
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            reward_value = float(reward)
            for traj in trajectories.values():
                traj.env_steps += 1
            selected_role = str((interaction or {}).get("role") or "")
            selected_source = str((interaction or {}).get("source") or "")
            selected_action = ((interaction or {}).get("action") or {}).get("action_name")
            selected = _selected_snapshot(
                buffer,
                selected_role,
                selected_action,
                policy=policies.get(selected_role),
            )
            if selected is not None and selected_source == "tensor_policy":
                traj = trajectories[selected_role]
                if selected.get("recorded_action_repaired_for_training"):
                    traj.repaired_action_records += 1
                if critic is not None:
                    with torch.no_grad():
                        selected["old_value"] = critic.value_snapshot(selected).detach()
                traj.steps.append(selected)
                traj.rewards.append(pending[selected_role] + reward_value)
                traj.dones.append(done)
                pending[selected_role] = 0.0
            elif selected_source == "tensor_policy" and selected_role in trajectories:
                if not buffer:
                    trajectories[selected_role].tensor_policy_recording_misses += 1
                else:
                    trajectories[selected_role].tensor_policy_snapshot_misses += 1
            for role, traj in trajectories.items():
                if role == selected_role and selected is not None:
                    continue
                if traj.steps:
                    traj.rewards[-1] += reward_value
                    if done:
                        traj.dones[-1] = True
                else:
                    pending[role] += reward_value
            if done:
                break

    _bootstrap_last_values(trajectories, policies, critic, team, obs, info)
    return {role: [traj] for role, traj in trajectories.items()}


def _bootstrap_last_values(trajectories: Mapping[str, Trajectory],
                           policies: Mapping[str, GoalConditionedPolicy],
                           critic: Optional[CentralizedTeamCritic],
                           team: Any,
                           obs: Any,
                           info: Mapping[str, Any]) -> None:
    for role, traj in trajectories.items():
        if not traj.steps or traj.dones[-1]:
            continue
        with torch.no_grad():
            if critic is not None:
                snap = {
                    "obs": obs,
                    "info": info,
                    "goal_vec": encode_goal(team.blackboard.goals),
                    "role_name": role,
                }
                traj.last_value = critic.value_snapshot(snap).detach()
            else:
                traj.last_value = policies[role].value_only(
                    obs,
                    info,
                    encode_goal(team.blackboard.goals),
                ).detach()


def _selected_interaction(team: Any, before_trace_len: int) -> Dict[str, Any]:
    trace = getattr(team.blackboard, "interaction_trace", [])
    if len(trace) <= before_trace_len:
        return {}
    return dict(trace[-1] or {})
