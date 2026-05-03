"""REINFORCE-style trainer for a single role policy against frozen teammates.

This is deliberately minimal. It plays N episodes with the target role policy
active (others heuristic), collects (log_prob, reward) trajectories, and does a
policy-gradient update. Swap in PPO later using the tensor_baseline as reference.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import torch
import torch.nn.functional as F

import civrealm  # noqa: F401  (registers envs)
import gymnasium

from civrealm.envs.freeciv_wrapper import LLMWrapper
from civrealm.configs import fc_args
from civrealm.civ_team import CivTeam
from civrealm.civ_team.nn.encoder import SharedEncoder


@dataclass
class TrainConfig:
    episodes: int = 16
    lr: float = 3e-4
    gamma: float = 0.99
    role: str = "governor"  # one of: governor | military | engineer
    hidden_dim: int = 128
    vocab_cap: int = 512
    max_steps_per_episode: int = 2048
    device: str = "cpu"


def make_policy(cfg: TrainConfig):
    from civrealm.civ_team.nn.policies import (
        MilitaryPolicy, EngineerPolicy, GovernorPolicy,
    )
    enc = SharedEncoder(hidden_dim=cfg.hidden_dim)
    cls = {"military": MilitaryPolicy,
           "engineer": EngineerPolicy,
           "governor": GovernorPolicy}[cfg.role]
    return cls(enc, vocab_cap=cfg.vocab_cap, device=cfg.device)


def _attach(team: CivTeam, role: str, policy):
    # Direct write; role objects expose .policy attr for military/engineer/governor.
    for r in team.roles:
        if r.name == role:
            r.policy = policy
            return
    raise KeyError(f"role {role!r} not found in team")


def train(cfg: TrainConfig,
          on_episode: Optional[Callable[[int, float], None]] = None):
    policy = make_policy(cfg)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)

    for ep in range(cfg.episodes):
        env = gymnasium.make("civrealm/FreecivBase-v0")
        env = LLMWrapper(env)
        team = CivTeam()
        _attach(team, cfg.role, policy)

        obs, info = env.reset(client_port=fc_args["client_port"])
        log_probs: List[torch.Tensor] = []
        policy_rewards: List[float] = []
        prev_score: float = 0.0

        for _ in range(cfg.max_steps_per_episode):
            # Hook into policy to capture the chosen action's log-prob.
            lp_holder: List[torch.Tensor] = []
            policy._last_log_prob = lp_holder  # noqa: SLF001

            action = team.act(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            shaped = float(reward) - prev_score * 0.0  # extend with role-shaped reward
            prev_score = float(reward)
            if lp_holder:
                log_probs.extend(lp_holder)
                policy_rewards.extend([shaped] * len(lp_holder))
            if terminated or truncated:
                break

        env.close()

        # Compute discounted returns.
        returns: List[float] = []
        G = 0.0
        for r in reversed(policy_rewards):
            G = r + cfg.gamma * G
            returns.append(G)
        returns.reverse()
        if not log_probs:
            if on_episode:
                on_episode(ep, 0.0)
            continue

        rets = torch.tensor(returns[:len(log_probs)], dtype=torch.float32, device=policy.device)
        if rets.numel() > 1:
            rets = (rets - rets.mean()) / (rets.std() + 1e-8)
        loss = -torch.stack([lp.squeeze() for lp in log_probs]).dot(rets)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if on_episode:
            on_episode(ep, float(loss.item()))

    return policy


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="governor")
    ap.add_argument("--episodes", type=int, default=4)
    args = ap.parse_args()
    cfg = TrainConfig(role=args.role, episodes=args.episodes)
    train(cfg, on_episode=lambda ep, loss: print(f"ep {ep} loss {loss:.4f}"))
