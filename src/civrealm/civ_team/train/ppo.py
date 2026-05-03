"""PPO trainer for goal-conditioned role policies.

Per-decision rollouts: each env step where the learned policy actually selects
an action becomes one PPO sample, with rewards from intervening non-policy
steps carried forward into the next policy decision. Updates re-run the policy
on stored snapshots over multiple epochs of minibatches with KL early-stop.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from civrealm.civ_team.nn.goal_conditioning import (
    GoalConditionedPolicy, encode_goal,
)
from civrealm.civ_team.nn.recording import policy_recording
from civrealm.civ_team.train.ctde import CentralizedTeamCritic
from civrealm.civ_team.train.goal_reward import goal_attainment_bonus


# A snapshot is produced by context-local policy recording. We type it loosely
# to keep the policy <-> trainer contract minimal.
Snapshot = Dict[str, Any]


@dataclass
class Trajectory:
    steps: List[Snapshot] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)  # one per snapshot
    dones: List[bool] = field(default_factory=list)
    last_value: torch.Tensor = field(default_factory=lambda: torch.tensor(0.0))
    env_steps: int = 0
    recorder_fires: int = 0
    tensor_policy_recording_misses: int = 0
    tensor_policy_snapshot_misses: int = 0
    repaired_action_records: int = 0

    def length(self) -> int:
        return len(self.steps)


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    target_kl: float = 0.02
    epochs_per_update: int = 4
    minibatch_size: int = 64
    max_grad_norm: float = 0.5
    rollout_steps: int = 1024
    goal_shaping_coef: float = 0.0
    goal_shaping_max_abs: float = 1.0
    prior_kl_coef: float = 0.0
    prior_kl_decay: float = 1.0


def gae(rewards: List[float], values: torch.Tensor, dones: List[bool],
        last_value: torch.Tensor, gamma: float, lam: float
        ) -> Tuple[torch.Tensor, torch.Tensor]:
    T = len(rewards)
    advs = torch.zeros(T)
    if T == 0:
        return advs, advs.clone()
    # Pull tensor data into Python floats once, not once per iteration.
    values_list = values.detach().cpu().tolist()
    advs_list = [0.0] * T
    gae_run = 0.0
    next_v = float(last_value.detach().item())
    next_nonterm = 0.0 if (dones and dones[-1]) else 1.0
    for t in range(T - 1, -1, -1):
        v = values_list[t]
        delta = rewards[t] + gamma * next_v * next_nonterm - v
        gae_run = delta + gamma * lam * next_nonterm * gae_run
        advs_list[t] = gae_run
        next_v = v
        next_nonterm = 0.0 if dones[t] else 1.0
    advs = torch.tensor(advs_list, dtype=values.dtype, device=values.device)
    returns = advs + values
    return advs, returns


class PPOTrainer:
    """Per-decision PPO with snapshot replay."""

    def __init__(self,
                 policy: GoalConditionedPolicy,
                 cfg: Optional[PPOConfig] = None,
                 centralized_critic: Optional[CentralizedTeamCritic] = None,
                 optimizer: Optional[torch.optim.Optimizer] = None):
        self.policy = policy
        self.cfg = cfg or PPOConfig()
        self.centralized_critic = centralized_critic
        params: List[torch.nn.Parameter] = list(policy.parameters())
        if centralized_critic is not None:
            params.extend(centralized_critic.parameters())
        self._trainable_params = params
        self.opt = optimizer or torch.optim.Adam(params, lr=self.cfg.lr)

    # --- rollout ----------------------------------------------------------
    def collect(self, env, attach: Callable[[object], None],
                max_steps: Optional[int] = None) -> Trajectory:
        max_steps = max_steps or self.cfg.rollout_steps
        traj = Trajectory()
        obs, info = env.reset()
        team = attach(env)

        buf: List[Snapshot] = []
        pending_reward = 0.0
        def record_snapshot(snap: Snapshot) -> None:
            traj.recorder_fires += 1
            buf.append(snap)

        with policy_recording(record_snapshot):
            for _ in range(max_steps):
                traj.env_steps += 1
                buf.clear()
                before_trace_len = len(getattr(team.blackboard, "interaction_trace", []))
                before_obs, before_info = obs, info
                action = team.act(obs, info)
                interaction = _selected_interaction(team, before_trace_len)
                goal_before = team.blackboard.goals
                obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                r = float(reward)
                goal_bonus = 0.0
                if self.cfg.goal_shaping_coef:
                    goal_bonus = goal_attainment_bonus(
                        before_obs,
                        before_info,
                        obs,
                        info,
                        goal_before,
                        action=action,
                        max_abs=self.cfg.goal_shaping_max_abs,
                    )
                    r += self.cfg.goal_shaping_coef * goal_bonus
                selected_role = str((interaction or {}).get("role") or "")
                selected_source = str((interaction or {}).get("source") or "")
                selected_action = ((interaction or {}).get("action") or {}).get("action_name")
                selected_snap = _selected_snapshot(
                    buf,
                    selected_role,
                    selected_action,
                    policy=self.policy,
                )
                if selected_snap is not None and selected_source == "tensor_policy":
                    snap = selected_snap
                    if snap.get("recorded_action_repaired_for_training"):
                        traj.repaired_action_records += 1
                    snap["goal_shaping_reward"] = goal_bonus
                    if self.centralized_critic is not None:
                        with torch.no_grad():
                            snap["old_value"] = (
                                self.centralized_critic.value_snapshot(snap)
                                .detach()
                            )
                    traj.steps.append(snap)
                    traj.rewards.append(pending_reward + r)
                    traj.dones.append(done)
                    pending_reward = 0.0
                else:
                    if (
                        selected_source == "tensor_policy"
                        and selected_role == str(getattr(self.policy, "role_name", ""))
                    ):
                        if not buf:
                            traj.tensor_policy_recording_misses += 1
                        else:
                            traj.tensor_policy_snapshot_misses += 1
                    if traj.steps:
                        traj.rewards[-1] += r
                        if done:
                            traj.dones[-1] = True
                    else:
                        pending_reward += r
                if done:
                    break

        # Bootstrap V(s_T) for the post-rollout state if we didn't end.
        if traj.steps and not traj.dones[-1]:
            with torch.no_grad():
                if self.centralized_critic is not None:
                    last_snap = {
                        "obs": obs,
                        "info": info,
                        "goal_vec": encode_goal(team.blackboard.goals),
                        "role_name": getattr(self.policy, "role_name", ""),
                    }
                    traj.last_value = self.centralized_critic.value_snapshot(last_snap).detach()
                else:
                    goal_vec = encode_goal(team.blackboard.goals)
                    traj.last_value = self.policy.value_only(obs, info, goal_vec).detach()
        else:
            traj.last_value = torch.tensor(0.0)
        return traj

    # --- update -----------------------------------------------------------
    def update(self, traj: Trajectory) -> Dict[str, float]:
        return self.update_many([traj])

    def update_many(self, trajectories: List[Trajectory]) -> Dict[str, float]:
        all_env_steps = sum(traj.env_steps for traj in trajectories)
        all_recorder_fires = sum(traj.recorder_fires for traj in trajectories)
        all_recording_misses = sum(
            traj.tensor_policy_recording_misses for traj in trajectories
        )
        all_snapshot_misses = sum(
            traj.tensor_policy_snapshot_misses for traj in trajectories
        )
        all_repaired_records = sum(traj.repaired_action_records for traj in trajectories)
        trajectories = [traj for traj in trajectories if traj.length() > 0]
        if not trajectories:
            return {
                "steps": 0,
                "env_steps": float(all_env_steps),
                "recorder_fires": float(all_recorder_fires),
                "tensor_policy_recording_misses": float(all_recording_misses),
                "tensor_policy_snapshot_misses": float(all_snapshot_misses),
                "repaired_action_records": float(all_repaired_records),
            }

        steps: List[Snapshot] = []
        rewards: List[float] = []
        adv_chunks: List[torch.Tensor] = []
        return_chunks: List[torch.Tensor] = []
        value_chunks: List[torch.Tensor] = []
        log_prob_chunks: List[torch.Tensor] = []
        for traj in trajectories:
            traj_values = torch.stack([s["old_value"].reshape(()) for s in traj.steps])
            traj_advs, traj_returns = gae(
                traj.rewards, traj_values, traj.dones, traj.last_value,
                self.cfg.gamma, self.cfg.gae_lambda,
            )
            steps.extend(traj.steps)
            rewards.extend(traj.rewards)
            adv_chunks.append(traj_advs)
            return_chunks.append(traj_returns)
            value_chunks.append(traj_values)
            log_prob_chunks.append(torch.stack([s["old_log_prob"] for s in traj.steps]))

        T = len(steps)
        device = next(self.policy.parameters()).device
        old_log_probs = torch.cat(log_prob_chunks).to(device)
        old_values = torch.cat(value_chunks).to(device)
        raw_advs = torch.cat(adv_chunks).to(device)
        advs = _normalize_advantages(raw_advs)
        returns = torch.cat(return_chunks).to(device)

        indices = list(range(T))
        mb = max(1, self.cfg.minibatch_size)
        pol_hist: List[float] = []
        val_hist: List[float] = []
        ent_hist: List[float] = []
        kl_hist: List[float] = []
        prior_kl_hist: List[float] = []
        group_count = 0
        max_group_size = 0
        singleton_groups = 0
        grouped_samples = 0
        early_stop = False
        epochs_run = 0

        for _epoch in range(self.cfg.epochs_per_update):
            random.shuffle(indices)
            kl_sum = 0.0
            kl_n = 0
            for start in range(0, T, mb):
                mb_idx = indices[start:start + mb]
                if not mb_idx:
                    continue
                pol_acc = torch.zeros((), device=device)
                val_acc = torch.zeros((), device=device)
                ent_acc = torch.zeros((), device=device)
                kl_acc = torch.zeros((), device=device)
                kl_n_mb = 0
                groups = _snapshot_groups(steps, mb_idx)
                for group in groups:
                    group_count += 1
                    grouped_samples += len(group)
                    max_group_size = max(max_group_size, len(group))
                    if len(group) == 1:
                        singleton_groups += 1
                    group_idx = torch.as_tensor(group, dtype=torch.long, device=device)
                    group_snaps = [steps[i] for i in group]
                    lps, ents, pol_values, log_dist = (
                        self.policy.evaluate_batch_distribution(group_snaps)
                    )
                    values = (
                        self.centralized_critic.value_batch(group_snaps)
                        if self.centralized_critic is not None
                        else pol_values
                    )
                    old_log_probs_group = old_log_probs[group_idx]
                    old_values_group = old_values[group_idx]
                    returns_group = returns[group_idx]
                    ratio = torch.exp(lps - old_log_probs_group)
                    group_advs = advs[group_idx]
                    pol = -torch.min(
                        ratio * group_advs,
                        torch.clamp(ratio, 1 - self.cfg.clip_range,
                                    1 + self.cfg.clip_range) * group_advs,
                    )
                    v_unclipped = (values - returns_group) ** 2
                    v_clipped = old_values_group + torch.clamp(
                        values - old_values_group,
                        -self.cfg.value_clip, self.cfg.value_clip,
                    )
                    vloss = 0.5 * torch.max(v_unclipped, (v_clipped - returns_group) ** 2)
                    pol_acc = pol_acc + pol.sum()
                    val_acc = val_acc + vloss.sum()
                    ent_acc = ent_acc + ents.sum()
                    if self.cfg.prior_kl_coef:
                        prior_kl = _prior_kl(log_dist, group_snaps)
                        if prior_kl.numel():
                            pol_acc = pol_acc + (
                                self.cfg.prior_kl_coef
                                * self.cfg.prior_kl_decay
                                * prior_kl.sum()
                            )
                            prior_kl_hist.append(float(prior_kl.mean().detach().item()))
                    with torch.no_grad():
                        approx_kl = _approx_kl(
                            old_log_probs_group, lps
                        ).clamp_min(0.0)
                        kl_acc = kl_acc + approx_kl.sum()
                        kl_n_mb += int(approx_kl.numel())
                if kl_n_mb:
                    kl_sum += float(kl_acc.item())
                    kl_n += kl_n_mb
                n = len(mb_idx)
                pol_loss = pol_acc / n
                val_loss = val_acc / n
                ent_bonus = ent_acc / n
                loss = (pol_loss
                        + self.cfg.value_coef * val_loss
                        - self.cfg.entropy_coef * ent_bonus)
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._trainable_params, self.cfg.max_grad_norm)
                self.opt.step()
                pol_hist.append(float(pol_loss.detach().item()))
                val_hist.append(float(val_loss.detach().item()))
                ent_hist.append(float(ent_bonus.detach().item()))
            epochs_run += 1
            kl_mean = kl_sum / max(kl_n, 1)
            kl_hist.append(kl_mean)
            if kl_mean > 1.5 * self.cfg.target_kl:
                early_stop = True
                break

        def _avg(xs: List[float]) -> float:
            return sum(xs) / len(xs) if xs else 0.0

        return {
            "steps": T,
            "env_steps": float(all_env_steps),
            "recorder_fires": float(all_recorder_fires),
            "tensor_policy_recording_misses": float(all_recording_misses),
            "tensor_policy_snapshot_misses": float(all_snapshot_misses),
            "repaired_action_records": float(all_repaired_records),
            "pol_loss": _avg(pol_hist),
            "val_loss": _avg(val_hist),
            "entropy": _avg(ent_hist),
            "kl": kl_hist[-1] if kl_hist else 0.0,
            "epochs": epochs_run,
            "early_stop": float(early_stop),
            "total_reward": float(sum(rewards)),
            "mean_reward": sum(rewards) / T,
            "trajectories": len(trajectories),
            "centralized_critic": float(self.centralized_critic is not None),
            "prior_kl": _avg(prior_kl_hist),
            "adv_mean_before_norm": float(raw_advs.mean().item()),
            "adv_std_before_norm": float(raw_advs.std(unbiased=False).item()) if T > 1 else 0.0,
            "batch_groups": float(group_count),
            "mean_group_size": float(grouped_samples / max(group_count, 1)),
            "batch_group_efficiency": float(grouped_samples / max(group_count, 1)),
            "batch_singleton_group_fraction": float(singleton_groups / max(group_count, 1)),
            "batch_max_group_size": float(max_group_size),
        }


def _normalize_advantages(advs: torch.Tensor) -> torch.Tensor:
    if advs.numel() <= 1:
        return advs - advs.mean()
    std = advs.std(unbiased=False)
    if torch.isfinite(std) and float(std.item()) > 1e-8:
        return (advs - advs.mean()) / std
    return advs - advs.mean()


def _snapshot_groups(steps: Sequence[Snapshot], indices: Sequence[int]) -> List[List[int]]:
    groups: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for idx in indices:
        groups[tuple(str(action) for action in steps[idx].get("legal", []))].append(idx)
    return list(groups.values())


def _selected_interaction(team: Any, before_trace_len: int) -> Dict[str, Any]:
    trace = getattr(team.blackboard, "interaction_trace", [])
    if len(trace) <= before_trace_len:
        return {}
    return dict(trace[-1] or {})


def _selected_snapshot(buffer: Sequence[Snapshot],
                       role: str,
                       action_name: Any,
                       *,
                       policy: Optional[GoalConditionedPolicy] = None,
                       ) -> Optional[Snapshot]:
    candidates = [
        snap for snap in buffer
        if str(snap.get("role_name") or "") == str(role)
    ]
    for snap in reversed(candidates):
        if _snapshot_action_name(snap) == str(action_name):
            return snap
    if policy is None:
        return None
    action_text = str(action_name)
    for snap in reversed(candidates):
        legal = [str(action) for action in snap.get("legal") or []]
        if action_text not in legal:
            continue
        retargeted = dict(snap)
        retargeted["recorded_action_original_idx"] = snap.get("action_idx")
        retargeted["recorded_action_original_name"] = _snapshot_action_name(snap)
        retargeted["recorded_action_final_name"] = action_text
        retargeted["recorded_action_repaired_for_training"] = True
        retargeted["action_idx"] = legal.index(action_text)
        with torch.no_grad():
            old_log_prob, _entropy, old_value = policy.evaluate(retargeted)
        retargeted["old_log_prob"] = old_log_prob.detach()
        retargeted["old_value"] = old_value.detach()
        return retargeted
    return None


def _snapshot_action_name(snapshot: Mapping[str, Any]) -> str:
    legal = list(snapshot.get("legal") or [])
    try:
        return str(legal[int(snapshot.get("action_idx", -1))])
    except (IndexError, TypeError, ValueError):
        return ""


def _approx_kl(old_log_probs: torch.Tensor, new_log_probs: torch.Tensor) -> torch.Tensor:
    log_ratio = old_log_probs - new_log_probs
    return torch.exp(log_ratio) - 1.0 - log_ratio


def _prior_kl(log_dist: torch.Tensor, snaps: List[Snapshot]) -> torch.Tensor:
    if log_dist.numel() == 0:
        return torch.zeros(0, device=log_dist.device)
    rows = []
    for snap in snaps:
        prior = snap.get("prior_probs")
        if prior is None:
            prior = snap.get("action_prior")
        if prior is None:
            rows.append(None)
            continue
        if isinstance(prior, torch.Tensor):
            vec = prior.detach().float().to(log_dist.device)
        else:
            vec = torch.tensor([float(v) for v in prior], dtype=torch.float32, device=log_dist.device)
        if vec.numel() != log_dist.shape[1]:
            rows.append(None)
            continue
        vec = torch.clamp(vec, min=1e-8)
        rows.append(vec / vec.sum())
    valid = [row for row in rows if row is not None]
    if not valid:
        return torch.zeros(0, device=log_dist.device)
    prior_probs = torch.stack(valid)
    current_log = log_dist[[idx for idx, row in enumerate(rows) if row is not None]]
    current_probs = current_log.exp()
    return (current_probs * (current_log - prior_probs.log())).sum(dim=-1)
