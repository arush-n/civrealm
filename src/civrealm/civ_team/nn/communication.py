"""Learned-message utilities for blackboard-mediated role communication."""
from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn


DEFAULT_COMM_DIM = 16


class RoleMessageHead(nn.Module):
    """Emit a bounded message vector from a role hidden state."""

    def __init__(self, d_model: int, comm_dim: int = DEFAULT_COMM_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, comm_dim),
            nn.Tanh(),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden)


def read_comm_vector(blackboard: Any,
                     recipient: str,
                     comm_dim: int = DEFAULT_COMM_DIM) -> torch.Tensor:
    """Aggregate recent role messages, excluding the recipient's own echo."""
    messages = getattr(blackboard, "learned_messages", {}) or {}
    rows = []
    weights = []
    turn = int(getattr(blackboard, "turn", 0) or 0)
    for sender, record in messages.items():
        if str(sender) == str(recipient) or not isinstance(record, Mapping):
            continue
        vector = _to_vector(record.get("vector"), comm_dim)
        age = max(0, turn - int(record.get("turn", turn) or turn))
        confidence = float(record.get("confidence", 1.0) or 1.0)
        weight = confidence / float(1 + age)
        rows.append(vector * weight)
        weights.append(weight)
    if not rows:
        return torch.zeros(comm_dim, dtype=torch.float32)
    denom = max(sum(weights), 1e-6)
    return torch.stack(rows).sum(dim=0) / denom


def message_record(vector: torch.Tensor,
                   turn: int,
                   confidence: float = 1.0) -> dict:
    clean = vector.detach().float().cpu().clamp(-1.0, 1.0).tolist()
    return {
        "kind": "civteam.learned_message.v1",
        "turn": int(turn),
        "confidence": float(confidence),
        "vector": clean,
    }


def _to_vector(value: Any, comm_dim: int) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        vec = value.detach().float().flatten()
    elif isinstance(value, (list, tuple)):
        vec = torch.tensor([float(v) for v in value], dtype=torch.float32).flatten()
    else:
        vec = torch.zeros(0, dtype=torch.float32)
    if vec.numel() >= comm_dim:
        return vec[:comm_dim]
    return torch.cat([vec, torch.zeros(comm_dim - vec.numel())])


def snapshot_comm_vec(snapshot: Mapping[str, Any], comm_dim: int) -> torch.Tensor:
    if comm_dim <= 0:
        return torch.zeros(0, dtype=torch.float32)
    return _to_vector(snapshot.get("comm_vec"), comm_dim)
