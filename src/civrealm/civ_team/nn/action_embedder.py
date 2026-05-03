"""Text-embedding-based action scorer.

Key idea: instead of a fixed vocab of action ids (which forces a rolling cache
and can't generalize across seeds with new actions), we embed each *legal
action name* as a small vector from its tokens, then score (state, action)
with a dot product. Works on any action string, zero-shot.

Tokens: lowercased, split on non-alphanumerics. Unknown tokens hash into
`n_buckets` using Python's stable hash (we add a small seed so it's reproducible
within a process run; for cross-run determinism swap to hashlib).
"""
from __future__ import annotations

from typing import List, Tuple

import hashlib

import torch
import torch.nn as nn


def _tokenize(s: str) -> List[str]:
    out, cur = [], []
    for ch in s.lower():
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def _bucket(tok: str, n_buckets: int) -> int:
    h = hashlib.md5(tok.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") % n_buckets


def tokens_to_ids(s: str, n_buckets: int, max_len: int = 8) -> Tuple[List[int], int]:
    toks = _tokenize(s)[:max_len]
    ids = [_bucket(t, n_buckets) for t in toks]
    return ids, len(ids)


class ActionTextEncoder(nn.Module):
    """Averages token embeddings for each action string, projects to d_model."""

    def __init__(self, d_model: int = 64, n_buckets: int = 4096, max_tokens: int = 8):
        super().__init__()
        self.n_buckets = n_buckets
        self.max_tokens = max_tokens
        self.emb = nn.Embedding(n_buckets, d_model)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )

    def encode_actions(self, actions: List[str]) -> torch.Tensor:
        """Returns (N_actions, d_model)."""
        if not actions:
            return torch.zeros(0, self.emb.embedding_dim, device=self.emb.weight.device)
        ids_list = []
        lens = []
        for a in actions:
            ids, n = tokens_to_ids(a, self.n_buckets, self.max_tokens)
            while len(ids) < self.max_tokens:
                ids.append(0)
            ids_list.append(ids)
            lens.append(max(n, 1))
        ids_t = torch.tensor(ids_list, dtype=torch.long, device=self.emb.weight.device)
        lens_t = torch.tensor(lens, dtype=torch.float32, device=self.emb.weight.device)
        tok_emb = self.emb(ids_t)  # (N, T, d)
        mean = tok_emb.sum(dim=1) / lens_t.unsqueeze(-1)
        return self.proj(mean)


class ActionScorer(nn.Module):
    """Scores legal actions by dot(state, action_embedding)."""

    def __init__(self, d_model: int = 64):
        super().__init__()
        self.state_proj = nn.Linear(d_model, d_model)
        self.log_temp = nn.Parameter(torch.zeros(1))

    def forward(self, state_emb: torch.Tensor,
                action_embs: torch.Tensor) -> torch.Tensor:
        # state_emb: (d,) or (B, d); action_embs: (N, d).
        if state_emb.dim() == 1:
            state_emb = state_emb.unsqueeze(0)  # (1, d)
        s = self.state_proj(state_emb)
        logits = s @ action_embs.t()           # (B, N)
        return logits * torch.exp(self.log_temp)
