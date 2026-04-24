"""PPO trainer for goal-conditioned role policies.

Supports on-policy rollouts from either the full-game env or a role-filtered
minitask env. Uses GAE(lambda), clipped surrogate loss, value clipping, and
entropy bonus. KL early-stop.

This replaces the REINFORCE skeleton in civrealm/civ_team/nn/train.py as the
recommended trainer going forward.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy


@dataclass
class Trajectory:
    log_probs: List[torch.Tensor] = field(default_factory=list)
    values: List[torch.Tensor] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    entropies: List[torch.Tensor] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)

    def length(self) -> int:
        return len(self.rewards)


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


def gae(rewards: List[float], values: List[torch.Tensor],
        dones: List[bool], last_value: torch.Tensor,
        gamma: float, lam: float) -> Tuple[torch.Tensor, torch.Tensor]:
    T = len(rewards)
    advs = torch.zeros(T)
    gae_run = 0.0
    next_v = float(last_value.item())
    next_nonterm = 0.0 if (dones and dones[-1]) else 1.0
    for t in reversed(range(T)):
        v = float(values[t].detach().item())
        r = rewards[t]
        delta = r + gamma * next_v * next_nonterm - v
        gae_run = delta + gamma * lam * next_nonterm * gae_run
        advs[t] = gae_run
        next_v = v
        next_nonterm = 0.0 if dones[t] else 1.0
    returns = advs + torch.tensor([float(v.detach().item()) for v in values])
    return advs, returns


class PPOTrainer:
    """Minimal PPO: collect a rollout, update, repeat."""

    def __init__(self, policy: GoalConditionedPolicy, cfg: Optional[PPOConfig] = None):
        self.policy = policy
        self.cfg = cfg or PPOConfig()
        self.opt = torch.optim.Adam(policy.parameters(), lr=self.cfg.lr)

    # --- rollout ----------------------------------------------------------
    def collect(self, env, attach: Callable[[object], None],
                max_steps: Optional[int] = None) -> Trajectory:
        """Run one rollout. `attach` wires the policy into a CivTeam for `env`."""
        max_steps = max_steps or self.cfg.rollout_steps
        traj = Trajectory()
        obs, info = env.reset()
        team = attach(env)  # caller instantiates CivTeam w/ our policy plugged in
        for _ in range(max_steps):
            lp_holder: List[torch.Tensor] = []
            self.policy._last_log_prob = lp_holder  # noqa: SLF001
            action = team.act(obs, info)
            # Value / entropy: re-encode the same ctx used during act.
            ctx = self._mock_ctx(obs, info, team)
            legal = self._legal_for_action(action, ctx)
            if legal:
                _h, logits, value = self.policy.forward(ctx, legal)
                ent = -(F.softmax(logits, -1) * F.log_softmax(logits, -1)).sum()
                traj.entropies.append(ent)
                traj.values.append(value.squeeze(0))
            else:
                traj.entropies.append(torch.tensor(0.0))
                traj.values.append(torch.tensor(0.0))

            if lp_holder:
                traj.log_probs.append(lp_holder[-1])
            else:
                traj.log_probs.append(torch.tensor(0.0))

            obs, reward, terminated, truncated, info = env.step(action)
            traj.rewards.append(float(reward))
            traj.dones.append(bool(terminated or truncated))
            if terminated or truncated:
                break
        return traj

    def _mock_ctx(self, obs, info, team):
        from civrealm.civ_team.roles.base import RoleContext
        return RoleContext(observation=obs, info=info,
                            blackboard=team.blackboard,
                            already_planned_actors=set())

    def _legal_for_action(self, action, ctx) -> List[str]:
        if action is None:
            return []
        ctrl_type, actor_id, _name = action
        avail = (ctx.info.get("available_actions") or {}).get(ctrl_type, {}) or {}
        actions = avail.get(actor_id, {})
        return [a for a, ok in (actions or {}).items() if ok]

    # --- update -----------------------------------------------------------
    def update(self, traj: Trajectory) -> Dict[str, float]:
        T = traj.length()
        if T == 0 or not traj.log_probs:
            return {"steps": 0}

        last_v = traj.values[-1].detach()
        advs, returns = gae(
            traj.rewards, traj.values, traj.dones, last_v,
            self.cfg.gamma, self.cfg.gae_lambda,
        )
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        old_log_probs = torch.stack([lp.detach() for lp in traj.log_probs])
        values_old = torch.stack([v.detach() for v in traj.values])
        new_log_probs = torch.stack(traj.log_probs)
        entropies = torch.stack(traj.entropies)

        pol_loss_tot = val_loss_tot = ent_tot = 0.0
        kl_tot = 0.0
        for _ in range(self.cfg.epochs_per_update):
            ratio = torch.exp(new_log_probs - old_log_probs)
            clipped = torch.clamp(ratio, 1 - self.cfg.clip_range, 1 + self.cfg.clip_range)
            pol_loss = -torch.min(ratio * advs, clipped * advs).mean()

            values_new = torch.stack([v for v in traj.values])
            val_unclipped = (values_new - returns) ** 2
            v_clipped = values_old + torch.clamp(
                values_new - values_old, -self.cfg.value_clip, self.cfg.value_clip)
            val_clipped = (v_clipped - returns) ** 2
            val_loss = 0.5 * torch.max(val_unclipped, val_clipped).mean()

            ent_bonus = entropies.mean()
            loss = (pol_loss
                    + self.cfg.value_coef * val_loss
                    - self.cfg.entropy_coef * ent_bonus)

            self.opt.zero_grad()
            loss.backward(retain_graph=True)
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(),
                                            self.cfg.max_grad_norm)
            self.opt.step()

            with torch.no_grad():
                approx_kl = (old_log_probs - new_log_probs).mean().abs().item()
            kl_tot = approx_kl
            pol_loss_tot = float(pol_loss.item())
            val_loss_tot = float(val_loss.item())
            ent_tot = float(ent_bonus.item())
            if approx_kl > 1.5 * self.cfg.target_kl:
                break

        return {
            "steps": T,
            "pol_loss": pol_loss_tot,
            "val_loss": val_loss_tot,
            "entropy": ent_tot,
            "kl": kl_tot,
            "mean_reward": sum(traj.rewards) / T,
        }
