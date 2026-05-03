"""Evaluation helpers for goal-conditioned policies."""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

from civrealm.civ_team.nn.communication import snapshot_comm_vec


def evaluate_one(policy: Any, snap: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = policy._encode_with_goal(
        snap["obs"], snap["info"], snap["goal_vec"],
        comm_vec=snapshot_comm_vec(snap, policy.comm_dim) if policy.comm_dim > 0 else None,
    )
    a_embs = policy.action_enc.encode_actions(snap["legal"])
    logits = policy.scorer(h, a_embs).squeeze(0)
    value = policy.value_head(h).squeeze()
    log_softmax = F.log_softmax(logits, dim=-1)
    probs = log_softmax.exp()
    idx = snap["action_idx"]
    return log_softmax[idx], -(probs * log_softmax).sum(), value


def evaluate_batch_distribution(policy: Any, snaps: Sequence[Dict[str, Any]]
                                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not snaps:
        empty = torch.zeros(0, device=next(policy.parameters()).device)
        return empty, empty, empty, torch.zeros(0, 0, device=empty.device)
    legal = list(snaps[0]["legal"])
    if any(list(snap["legal"]) != legal for snap in snaps):
        raise ValueError("evaluate_batch requires identical legal actions")
    h = policy._encode_with_goal_batch(snaps)
    a_embs = policy.action_enc.encode_actions(legal)
    logits = policy.scorer(h, a_embs)
    values = policy.value_head(h).squeeze(-1)
    log_softmax = F.log_softmax(logits, dim=-1)
    probs = log_softmax.exp()
    idx = torch.tensor([int(snap["action_idx"]) for snap in snaps],
                       dtype=torch.long, device=logits.device)
    rows = torch.arange(len(snaps), device=logits.device)
    log_probs = log_softmax[rows, idx]
    entropies = -(probs * log_softmax).sum(dim=-1)
    return log_probs, entropies, values, log_softmax
