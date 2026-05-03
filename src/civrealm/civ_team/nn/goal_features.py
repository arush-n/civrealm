"""Goal and scalar feature encoders for tensor policies."""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.runtime.domain_model.state_summary import count_entities


GOAL_FEATURE_DIM = 8
SCALAR_FEATURE_DIM = 6


def encode_goal(goal: Optional[GoalVector]) -> torch.Tensor:
    g = goal or GoalVector()
    return torch.tensor([
        g.expansion_weight,
        g.military_weight,
        g.tech_weight,
        g.diplomacy_weight,
        float(g.primary_rival_player_id is not None),
        float(bool(g.tech_focus)),
        float(bool(g.build_focus)),
        float(bool(g.notes)),
    ], dtype=torch.float32)


def scalar_feats(info: Dict[str, Any], observation: Any = None) -> torch.Tensor:
    llm_info = info.get("llm_info", {}) or {}
    turn = float(info.get("turn", 0))
    n_players = len(llm_info.get("others_player", {}) or {})
    if n_players == 0:
        n_players = count_entities(info, observation, "others_player")
    return torch.tensor([
        turn, n_players, 0.0, 0.0, 0.0, 0.0,
    ][:SCALAR_FEATURE_DIM], dtype=torch.float32)
