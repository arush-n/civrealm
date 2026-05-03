"""Learned arbiter: a small NN that picks which proposal to fire each step.

Replaces the fixed priority formula in `arbiter.py`. Training signal:
  1. Log (state_features, proposals, chosen_proposal_idx, follow_up_reward).
  2. Train the arbiter to output argmax = index of the proposal whose
     follow-up reward is highest, weighted by the advantage.

This is a simple supervised/imitation setup first; swap to policy gradient
over arbiter choices later.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from civrealm.civ_team.arbiter import Arbiter, Proposal
from civrealm.civ_team.blackboard import TeamBlackboard


ROLE_VOCAB = ["military", "diplomat", "governor", "engineer",
               "science", "economy", "strategist"]
ROLE_ID = {r: i for i, r in enumerate(ROLE_VOCAB)}


@dataclass
class ArbiterFeatures:
    """Per-proposal feature vector for the arbiter network."""
    role_onehot: List[float]
    score: float
    urgency: float
    goal_weights: List[float]  # [expansion, military, tech, diplomacy]

    @staticmethod
    def build(proposal: Proposal, bb: TeamBlackboard) -> "ArbiterFeatures":
        oh = [0.0] * len(ROLE_VOCAB)
        if proposal.role_name in ROLE_ID:
            oh[ROLE_ID[proposal.role_name]] = 1.0
        g = bb.goals.normalized()
        return ArbiterFeatures(
            role_onehot=oh,
            score=proposal.score,
            urgency=proposal.urgency,
            goal_weights=[g.expansion_weight, g.military_weight,
                           g.tech_weight, g.diplomacy_weight],
        )

    def as_tensor(self) -> torch.Tensor:
        return torch.tensor(
            self.role_onehot + [self.score, self.urgency] + self.goal_weights,
            dtype=torch.float32,
        )


def _feature_dim() -> int:
    return len(ROLE_VOCAB) + 2 + 4  # onehot + score + urgency + 4 goal axes


class LearnedArbiter(Arbiter):
    """Arbiter whose priority() is a tiny NN over per-proposal features."""

    def __init__(self, hidden_dim: int = 32, fallback_weight: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(_feature_dim(), hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.fallback_weight = fallback_weight  # blend with heuristic formula

    def priority(self, p: Proposal, bb: TeamBlackboard) -> float:
        heur = super().priority(p, bb)
        with torch.no_grad():
            feats = ArbiterFeatures.build(p, bb).as_tensor()
            nn_score = float(self.net(feats).item())
        return (1.0 - self.fallback_weight) * nn_score + self.fallback_weight * heur


def train_arbiter_from_replay(arbiter: LearnedArbiter,
                               replay: List[Dict[str, Any]],
                               epochs: int = 5,
                               lr: float = 1e-3,
                               batch_size: int = 64) -> List[float]:
    """Supervised training.

    Each replay row must be a dict:
      { "proposals": list[Proposal],
        "chosen_idx": int,
        "follow_up_reward": float }

    Loss: CE on chosen_idx, weighted by sign(follow_up_reward).
    """
    opt = torch.optim.Adam(arbiter.net.parameters(), lr=lr)
    losses: List[float] = []
    for _ in range(epochs):
        total_loss = 0.0
        n = 0
        for start in range(0, len(replay), batch_size):
            batch = replay[start:start + batch_size]
            loss = torch.tensor(0.0)
            for row in batch:
                props = row["proposals"]
                if not props:
                    continue
                bb = row.get("blackboard")
                if bb is None:
                    continue
                feats = torch.stack([
                    ArbiterFeatures.build(p, bb).as_tensor() for p in props
                ])
                logits = arbiter.net(feats).squeeze(-1)
                target = torch.tensor(row["chosen_idx"], dtype=torch.long)
                weight = torch.tensor(float(row.get("follow_up_reward", 0.0)))
                ce = F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
                loss = loss + ce * (1.0 + weight.clamp(min=-1, max=1))
                n += 1
            if n == 0:
                continue
            loss = loss / max(n, 1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        losses.append(total_loss)
    return losses
