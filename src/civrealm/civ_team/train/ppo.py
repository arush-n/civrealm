"""PPO trainer for goal-conditioned role policies.

Each rollout step stores everything needed to *recompute* logits and values
during the update: a snapshot of obs/info/goals + the legal action list +
the chosen action index + frozen old log-prob and value. The update then
runs the policy fresh on those snapshots in minibatches, so the
policy-ratio, KL, and value loss are real.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy
from civrealm.civ_team.roles.base import RoleContext


@dataclass
class StepRecord:
    obs: Any
    info: Dict[str, Any]
    goals: GoalVector             # snapshot at decision time
    legal: List[str]
    action_idx: int               # index into legal
    old_log_prob: torch.Tensor    # detached scalar
    old_value: torch.Tensor       # detached scalar
    reward: float = 0.0
    done: bool = False


@dataclass
class Trajectory:
    steps: List[StepRecord] = field(default_factory=list)
    last_value: Optional[torch.Tensor] = None  # bootstrap value at end
    team: Any = None                            # CivTeam used for the rollout

    @property
    def rewards(self) -> List[float]:
        return [s.reward for s in self.steps]

    @property
    def dones(self) -> List[bool]:
        return [s.done for s in self.steps]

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


def _gae(rewards: List[float], values: List[float], dones: List[bool],
         last_value: float, gamma: float, lam: float
         ) -> Tuple[torch.Tensor, torch.Tensor]:
    T = len(rewards)
    advs = torch.zeros(T)
    gae_run = 0.0
    next_v = last_value
    next_nonterm = 0.0 if (dones and dones[-1]) else 1.0
    for t in reversed(range(T)):
        v = values[t]
        delta = rewards[t] + gamma * next_v * next_nonterm - v
        gae_run = delta + gamma * lam * next_nonterm * gae_run
        advs[t] = gae_run
        next_v = v
        next_nonterm = 0.0 if dones[t] else 1.0
    returns = advs + torch.tensor(values)
    return advs, returns


class PPOTrainer:
    """Real PPO: collect snapshots, then update with recomputed logits/values."""

    def __init__(self, policy: GoalConditionedPolicy,
                 cfg: Optional[PPOConfig] = None):
        self.policy = policy
        self.cfg = cfg or PPOConfig()
        self.opt = torch.optim.Adam(policy.parameters(), lr=self.cfg.lr)

    # --- rollout ----------------------------------------------------------

    def collect(self, env, attach: Callable[[object], Any],
                max_steps: Optional[int] = None) -> Trajectory:
        max_steps = max_steps or self.cfg.rollout_steps
        traj = Trajectory()
        obs, info = env.reset()
        team = attach(env)
        # Expose team on env + trainer so downstream hooks (e.g. arbiter
        # replay drain in curriculum_runner) can find it on either path.
        try:
            setattr(env, "_team", team)
        except Exception:
            pass
        self._last_team = team
        traj.team = team

        last_obs, last_info = obs, info
        for _ in range(max_steps):
            ctx = self._mock_ctx(obs, info, team)
            action = team.act(obs, info)
            legal = self._legal_for_action(action, ctx)
            if action is not None and legal:
                with torch.no_grad():
                    _h, logits, value = self.policy.forward(ctx, legal)
                lp_all = F.log_softmax(logits, dim=-1)
                # Match the chosen action_name back to its index in legal.
                try:
                    a_idx = legal.index(action[2])
                except ValueError:
                    a_idx = int(torch.argmax(logits).item())
                old_lp = lp_all[a_idx].detach()
                old_v = value.squeeze(0).detach()
            else:
                a_idx = -1
                old_lp = torch.tensor(0.0)
                old_v = torch.tensor(0.0)

            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            if a_idx >= 0:
                traj.steps.append(StepRecord(
                    obs=last_obs, info=last_info,
                    goals=copy.deepcopy(team.blackboard.goals),
                    legal=list(legal), action_idx=a_idx,
                    old_log_prob=old_lp, old_value=old_v,
                    reward=float(reward), done=done,
                ))
            last_obs, last_info = obs, info
            if done:
                break

        # Bootstrap value at the final state (zero if terminal).
        if traj.steps and not traj.steps[-1].done:
            ctx = self._mock_ctx(last_obs, last_info, team)
            avail = (last_info or {}).get("available_actions") or {}
            any_legal: List[str] = []
            for ctrl_actors in avail.values():
                for actions in (ctrl_actors or {}).values():
                    any_legal = [a for a, ok in (actions or {}).items() if ok]
                    if any_legal:
                        break
                if any_legal:
                    break
            if any_legal:
                with torch.no_grad():
                    _h, _logits, last_v = self.policy.forward(ctx, any_legal)
                traj.last_value = last_v.squeeze(0).detach()
            else:
                traj.last_value = torch.tensor(0.0)
        else:
            traj.last_value = torch.tensor(0.0)
        return traj

    def _mock_ctx(self, obs, info, team) -> RoleContext:
        return RoleContext(
            observation=obs, info=info,
            blackboard=team.blackboard,
            already_planned_actors=set(),
        )

    def _legal_for_action(self, action, ctx) -> List[str]:
        if action is None:
            return []
        ctrl_type, actor_id, _name = action
        avail = (ctx.info.get("available_actions") or {}).get(ctrl_type, {}) or {}
        actions = avail.get(actor_id) or avail.get(str(actor_id), {})
        return [a for a, ok in (actions or {}).items() if ok]

    # --- update -----------------------------------------------------------

    def _replay_ctx(self, step: StepRecord, team_blackboard) -> RoleContext:
        """Build a RoleContext that mirrors the decision state of `step`.

        Uses a fresh single-use blackboard wrapper so the goal-conditioning
        sees the same GoalVector that was active when the action was taken.
        """
        bb = copy.copy(team_blackboard)
        bb.goals = step.goals
        return RoleContext(observation=step.obs, info=step.info,
                            blackboard=bb, already_planned_actors=set())

    def update(self, traj: Trajectory) -> Dict[str, float]:
        T = traj.length()
        if T == 0:
            return {"steps": 0}

        # Need a blackboard for ctx replay. Pull from the first step's source
        # by building a throwaway one with identical type.
        from civrealm.civ_team.blackboard import TeamBlackboard
        replay_bb = TeamBlackboard()

        old_values = [float(s.old_value.item()) for s in traj.steps]
        last_v = float(traj.last_value.item()) if traj.last_value is not None else 0.0
        advs, returns = _gae(traj.rewards, old_values, traj.dones, last_v,
                              self.cfg.gamma, self.cfg.gae_lambda)
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        old_log_probs = torch.stack([s.old_log_prob for s in traj.steps])
        old_values_t = torch.tensor(old_values)

        idx_all = list(range(T))
        approx_kl = 0.0
        last_pol_loss = last_val_loss = last_ent = 0.0

        for _epoch in range(self.cfg.epochs_per_update):
            # Shuffle for minibatching.
            import random
            random.shuffle(idx_all)
            for start in range(0, T, self.cfg.minibatch_size):
                mb = idx_all[start:start + self.cfg.minibatch_size]
                if not mb:
                    continue

                new_lps: List[torch.Tensor] = []
                new_vs: List[torch.Tensor] = []
                ents: List[torch.Tensor] = []
                for i in mb:
                    s = traj.steps[i]
                    ctx = self._replay_ctx(s, replay_bb)
                    _h, logits, value = self.policy.forward(ctx, s.legal)
                    lp = F.log_softmax(logits, dim=-1)
                    p = F.softmax(logits, dim=-1)
                    new_lps.append(lp[s.action_idx])
                    new_vs.append(value.squeeze(0))
                    ents.append(-(p * lp).sum())

                new_log_probs = torch.stack(new_lps)
                new_values = torch.stack(new_vs)
                ent_b = torch.stack(ents).mean()

                old_lp_mb = old_log_probs[mb]
                old_v_mb = old_values_t[mb]
                adv_mb = advs[mb]
                ret_mb = returns[mb]

                ratio = torch.exp(new_log_probs - old_lp_mb)
                clipped = torch.clamp(ratio, 1 - self.cfg.clip_range,
                                       1 + self.cfg.clip_range)
                pol_loss = -torch.min(ratio * adv_mb, clipped * adv_mb).mean()

                v_unclipped = (new_values - ret_mb) ** 2
                v_clipped = old_v_mb + torch.clamp(
                    new_values - old_v_mb,
                    -self.cfg.value_clip, self.cfg.value_clip)
                v_clip_loss = (v_clipped - ret_mb) ** 2
                val_loss = 0.5 * torch.max(v_unclipped, v_clip_loss).mean()

                loss = (pol_loss
                         + self.cfg.value_coef * val_loss
                         - self.cfg.entropy_coef * ent_b)

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.cfg.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    approx_kl = float((old_lp_mb - new_log_probs).mean().abs().item())
                last_pol_loss = float(pol_loss.item())
                last_val_loss = float(val_loss.item())
                last_ent = float(ent_b.item())

            if approx_kl > 1.5 * self.cfg.target_kl:
                break

        return {
            "steps": T,
            "pol_loss": last_pol_loss,
            "val_loss": last_val_loss,
            "entropy": last_ent,
            "kl": approx_kl,
            "mean_reward": sum(traj.rewards) / T,
        }
