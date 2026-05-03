"""NN role policies.

Each policy takes (civ embedding, list of legal action strings) and returns
one action. Unknown actions get a fresh id from a rolling vocabulary, so
training can start against whatever the env yields on a given seed.

Contract expected by the roles:
  - act_unit(ctx, actor_id, legal)  -> (action_name, score) or action_name
  - act_city(ctx, city_id,  legal)  -> (action_name, score) or action_name
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from civrealm.civ_team.nn.encoder import SharedEncoder, encode_state


def build_action_vocab(seed_actions: Optional[List[str]] = None) -> dict:
    vocab: dict = {}
    for a in (seed_actions or []):
        vocab.setdefault(a, len(vocab))
    return vocab


class RolePolicyHead(nn.Module):
    """MLP head that scores a fixed set of action-ids, then masks to legal ids."""

    def __init__(self, hidden_dim: int, vocab_cap: int = 512):
        super().__init__()
        self.vocab_cap = vocab_cap
        self.hidden_dim = hidden_dim
        self.logits = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, vocab_cap),
        )
        self.value = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.logits(h), self.value(h)


class _BaseRolePolicy:
    """Shared utilities; not an nn.Module so it can hold encoder+head separately."""

    def __init__(self, encoder: SharedEncoder,
                 vocab_cap: int = 512,
                 device: Optional[str] = None,
                 deterministic: bool = False):
        self.encoder = encoder
        self.head = RolePolicyHead(encoder.hidden_dim, vocab_cap=vocab_cap)
        self.vocab: dict = {}
        self.vocab_cap = vocab_cap
        self.device = torch.device(device or "cpu")
        self.encoder.to(self.device)
        self.head.to(self.device)
        self.deterministic = deterministic

    def _id(self, action: str) -> int:
        if action not in self.vocab:
            if len(self.vocab) >= self.vocab_cap:
                return 0  # overflow: collapse to slot 0
            self.vocab[action] = len(self.vocab)
        return self.vocab[action]

    def _select(self, ctx, legal: List[str]) -> Tuple[str, float]:
        if not legal:
            return None, 0.0
        feats = encode_state(ctx.info, ctx.blackboard.goals, ctx.observation).to(self.device)
        h = self.encoder(feats)
        logits, _value = self.head(h)
        logits = logits.squeeze(0)

        mask = torch.full_like(logits, float("-inf"))
        legal_ids = [self._id(a) for a in legal]
        for lid in legal_ids:
            mask[lid] = 0.0
        masked = logits + mask

        if self.deterministic:
            idx = int(torch.argmax(masked).item())
        else:
            probs = F.softmax(masked, dim=-1)
            idx = int(torch.multinomial(probs, 1).item())
        log_prob = F.log_softmax(masked, dim=-1)[idx]
        holder = getattr(self, "_last_log_prob", None)
        if isinstance(holder, list):
            holder.append(log_prob)

        # map back: idx is the action-id; find which legal matches
        for a, aid in zip(legal, legal_ids):
            if aid == idx:
                score = float(torch.sigmoid(masked[aid]).item())
                return a, score
        # fallback
        return legal[0], 0.0

    # Weight management -----------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "encoder": self.encoder.state_dict(),
            "head": self.head.state_dict(),
            "vocab": dict(self.vocab),
        }

    def load_state_dict(self, sd: dict) -> None:
        self.encoder.load_state_dict(sd["encoder"])
        self.head.load_state_dict(sd["head"])
        self.vocab = dict(sd.get("vocab", {}))

    def parameters(self):
        yield from self.encoder.parameters()
        yield from self.head.parameters()


class MilitaryPolicy(_BaseRolePolicy):
    def act_unit(self, ctx, actor_id: int, legal: List[str]):
        return self._select(ctx, legal)


class EngineerPolicy(_BaseRolePolicy):
    def act_unit(self, ctx, unit_name: str, legal: List[str]):
        return self._select(ctx, legal)


class GovernorPolicy(_BaseRolePolicy):
    def act_city(self, ctx, city_id: int, legal: List[str]):
        return self._select(ctx, legal)
