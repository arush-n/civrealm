"""Learned arbiter: a small NN that scores each proposal each step.

Two key changes over v1:

1. Richer features. Per-proposal we now encode:
     - role one-hot
     - ctrl_type one-hot
     - action-family one-hot (attack/build/produce/research/...)
     - proposal score & urgency
     - on-goal indicator (does action family align with the dominant goal axis)
     - goal weights (4)
     - state context: turn-bucket, city/unit/enemy counts, threat ratio

2. Pairwise margin ranking objective. Replays log ALL candidate proposals
   plus a delayed outcome. Loss = margin ranking on (chosen, alt) pairs;
   negative outcomes flip the direction so a bad chosen becomes a strong
   "avoid this" example instead of getting near-zero CE weight.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from civrealm.civ_team.arbiter import Arbiter, Proposal
from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.state_summary import count_entities


ROLE_VOCAB = ["military", "diplomat", "governor", "engineer",
               "science", "economy", "strategist", "utility"]
ROLE_ID = {r: i for i, r in enumerate(ROLE_VOCAB)}

CTRL_VOCAB = ["unit", "city", "gov", "tech", "dipl", "player"]
CTRL_ID = {c: i for i, c in enumerate(CTRL_VOCAB)}

ACTION_FAMILIES = [
    "attack", "fortify", "move", "build", "produce", "research",
    "trade", "treaty", "settle", "explore", "other",
]
FAMILY_ID = {f: i for i, f in enumerate(ACTION_FAMILIES)}


def action_family(action_name: str) -> str:
    a = (action_name or "").lower().replace("_", " ")
    if "attack" in a or "bombard" in a:        return "attack"
    if "fortify" in a or "sentry" in a:        return "fortify"
    if "explore" in a:                          return "explore"
    if a.startswith("goto") or a.startswith("move"):
        return "move"
    if "build city" in a or "settle" in a:     return "settle"
    if "build" in a or "irrigation" in a or "mine" in a or "road" in a:
        return "build"
    if "produce" in a:                         return "produce"
    if "research" in a:                        return "research"
    if "trade" in a:                           return "trade"
    if "treaty" in a or "peace" in a or "war" in a: return "treaty"
    return "other"


def _onehot(idx: int, n: int) -> List[float]:
    v = [0.0] * n
    if 0 <= idx < n:
        v[idx] = 1.0
    return v


def _on_goal(family: str, goals: GoalVector) -> float:
    weights = {
        "expansion": goals.expansion_weight,
        "military":  goals.military_weight,
        "tech":      goals.tech_weight,
        "diplomacy": goals.diplomacy_weight,
    }
    dom = max(weights, key=weights.get)
    align = {
        "expansion": {"settle", "build", "produce", "explore", "move"},
        "military":  {"attack", "fortify", "move"},
        "tech":      {"research", "produce", "build"},
        "diplomacy": {"trade", "treaty"},
    }
    return 1.0 if family in align[dom] else 0.0


@dataclass
class ArbiterFeatures:
    role_onehot: List[float]
    ctrl_onehot: List[float]
    family_onehot: List[float]
    score: float
    urgency: float
    on_goal: float
    goal_weights: List[float]
    state_ctx: List[float]

    @staticmethod
    def build(p: Proposal, bb: TeamBlackboard,
               info: Optional[Dict] = None, obs: Any = None
               ) -> "ArbiterFeatures":
        info = info or {}
        g = bb.goals.normalized()
        family = action_family(p.action_name)
        n_cities = count_entities(info, obs, "city")
        n_units = count_entities(info, obs, "unit")
        n_enemies = count_entities(info, obs, "others_unit")
        threat = float(n_enemies) / max(float(n_units), 1.0)
        return ArbiterFeatures(
            role_onehot=_onehot(ROLE_ID.get(p.role_name, -1), len(ROLE_VOCAB)),
            ctrl_onehot=_onehot(CTRL_ID.get(p.ctrl_type, -1), len(CTRL_VOCAB)),
            family_onehot=_onehot(FAMILY_ID.get(family, FAMILY_ID["other"]),
                                   len(ACTION_FAMILIES)),
            score=p.score, urgency=p.urgency, on_goal=_on_goal(family, g),
            goal_weights=[g.expansion_weight, g.military_weight,
                           g.tech_weight, g.diplomacy_weight],
            state_ctx=[
                min(int(info.get("turn", 0)), 400) / 400.0,
                float(n_cities), float(n_units), float(n_enemies), threat,
            ],
        )

    def as_tensor(self) -> torch.Tensor:
        return torch.tensor(
            self.role_onehot + self.ctrl_onehot + self.family_onehot
            + [self.score, self.urgency, self.on_goal]
            + self.goal_weights + self.state_ctx,
            dtype=torch.float32,
        )


def feature_dim() -> int:
    return (len(ROLE_VOCAB) + len(CTRL_VOCAB) + len(ACTION_FAMILIES)
             + 3 + 4 + 5)


class LearnedArbiter(Arbiter):
    """Arbiter whose priority() is a tiny NN over richer per-proposal features."""

    def __init__(self, hidden_dim: int = 64, fallback_weight: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim(), hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.fallback_weight = fallback_weight
        # Per-step candidate log; the runtime should copy entries into a
        # replay buffer and fill in `outcome` after the follow-up reward
        # window closes.
        self.last_step_log: List[Dict[str, Any]] = []

    def _score_proposal(self, p: Proposal, bb: TeamBlackboard,
                         info: Optional[Dict] = None,
                         obs: Any = None) -> float:
        with torch.no_grad():
            feats = ArbiterFeatures.build(p, bb, info, obs).as_tensor()
            return float(self.net(feats).item())

    def priority(self, p: Proposal, bb: TeamBlackboard) -> float:
        heur = super().priority(p, bb)
        nn_score = self._score_proposal(p, bb)
        return ((1.0 - self.fallback_weight) * nn_score
                 + self.fallback_weight * heur)

    def log_step(self, proposals: List[Proposal], chosen_idx: int,
                  bb: TeamBlackboard, info: Optional[Dict] = None,
                  obs: Any = None) -> Dict[str, Any]:
        """Record this step's full candidate set. `outcome` filled in later."""
        feats = [ArbiterFeatures.build(p, bb, info, obs).as_tensor()
                  for p in proposals]
        entry = {
            "candidates": feats,
            "chosen_idx": int(chosen_idx),
            "outcome": None,
            "blackboard_goals": bb.goals.as_dict(),
        }
        self.last_step_log.append(entry)
        return entry


# --- Pairwise ranking trainer ----------------------------------------------

def train_arbiter_pairwise(arbiter: LearnedArbiter,
                            replay: List[Dict[str, Any]],
                            epochs: int = 5,
                            lr: float = 1e-3,
                            batch_size: int = 64,
                            margin: float = 0.5) -> List[float]:
    """Margin ranking on (chosen vs alt) pairs, weighted by outcome.

    Each replay row:
      {"candidates": [feat_tensor, ...],
       "chosen_idx":  int,
       "outcome":     float}   +ve = good, -ve = bad, 0 = drop
    """
    opt = torch.optim.Adam(arbiter.net.parameters(), lr=lr)
    losses: List[float] = []
    for _ in range(epochs):
        total = 0.0
        for start in range(0, len(replay), batch_size):
            batch = replay[start:start + batch_size]
            opt.zero_grad()
            loss = torch.tensor(0.0)
            n_pairs = 0
            for row in batch:
                cands = row.get("candidates") or []
                if len(cands) < 2:
                    continue
                outcome = float(row.get("outcome", 0.0) or 0.0)
                if outcome == 0.0:
                    continue
                k = int(row["chosen_idx"])
                if not (0 <= k < len(cands)):
                    continue
                feats = torch.stack(cands)
                scores = arbiter.net(feats).squeeze(-1)
                weight = min(abs(outcome), 5.0)
                for j in range(len(cands)):
                    if j == k:
                        continue
                    if outcome > 0:
                        loss = loss + weight * F.relu(
                            margin - (scores[k] - scores[j]))
                    else:
                        loss = loss + weight * F.relu(
                            margin - (scores[j] - scores[k]))
                    n_pairs += 1
            if n_pairs == 0:
                continue
            loss = loss / n_pairs
            loss.backward()
            opt.step()
            total += float(loss.item())
        losses.append(total)
    return losses


# --- Back-compat: route old call into pairwise when possible. -------------

def train_arbiter_from_replay(arbiter: LearnedArbiter,
                               replay: List[Dict[str, Any]],
                               epochs: int = 5,
                               lr: float = 1e-3,
                               batch_size: int = 64) -> List[float]:
    if replay and "candidates" in replay[0] and "outcome" in replay[0]:
        return train_arbiter_pairwise(
            arbiter, replay, epochs=epochs, lr=lr, batch_size=batch_size)
    # Legacy CE path for old logs.
    opt = torch.optim.Adam(arbiter.net.parameters(), lr=lr)
    losses: List[float] = []
    for _ in range(epochs):
        total = 0.0
        for start in range(0, len(replay), batch_size):
            batch = replay[start:start + batch_size]
            opt.zero_grad()
            loss = torch.tensor(0.0)
            n = 0
            for row in batch:
                props = row.get("proposals") or []
                bb = row.get("blackboard")
                if not props or bb is None:
                    continue
                feats = torch.stack([
                    ArbiterFeatures.build(p, bb).as_tensor() for p in props
                ])
                logits = arbiter.net(feats).squeeze(-1)
                target = torch.tensor(int(row["chosen_idx"]))
                weight = float(row.get("follow_up_reward", 0.0) or 0.0)
                ce = F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
                loss = loss + ce * (1.0 + max(min(weight, 1.0), -1.0))
                n += 1
            if n == 0:
                continue
            loss = loss / n
            loss.backward()
            opt.step()
            total += float(loss.item())
        losses.append(total)
    return losses
