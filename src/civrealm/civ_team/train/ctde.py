"""Centralized-training/decentralized-execution helpers for CivTeam."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from civrealm.civ_team.nn.team_features import (
    TEAM_FEATURE_DIM,
    team_features_from_ctx,
    team_features_from_snapshot,
)


class CentralizedTeamCritic(nn.Module):
    """Shared value function over joint blackboard/team features.

    Role policies still execute independently. During training, this critic can
    see team-level counts, goals, threat, source mix, and role identity for
    better multi-agent credit assignment.
    """

    def __init__(self, input_dim: int = TEAM_FEATURE_DIM, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 1:
            features = features.unsqueeze(0)
        return self.net(features.float()).squeeze(-1)

    def value_ctx(self, ctx: Any, role_name: str = "") -> torch.Tensor:
        device = next(self.parameters()).device
        return self(team_features_from_ctx(ctx, role_name).to(device)).reshape(())

    def value_snapshot(self, snapshot: Mapping[str, Any]) -> torch.Tensor:
        device = next(self.parameters()).device
        return self(team_features_from_snapshot(snapshot).to(device)).reshape(())

    def value_batch(self, snapshots: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        device = next(self.parameters()).device
        if not snapshots:
            return torch.zeros(0, device=device)
        rows = torch.stack([team_features_from_snapshot(snap) for snap in snapshots]).to(device)
        return self(rows)
