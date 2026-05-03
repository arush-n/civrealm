"""Shared civ-state encoder.

Produces a fixed-size embedding from info/llm_info summary features. Keep it
small and fast. A richer tensor-space encoder (full transformer over unit/city
sequences, like tensor_agents/civrealm-tensor-baseline) can replace this
without changing the role interface.
"""
from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from civrealm.civ_team.runtime.domain_model.state_summary import count_entities


STATE_FEATURE_DIM = 16  # keep in sync with encode_state


def encode_state(info: Dict[str, Any], goals_vec=None,
                 observation: Any = None) -> torch.Tensor:
    """Compact hand-crafted summary. Returns (STATE_FEATURE_DIM,) float tensor."""
    llm_info = info.get("llm_info", {}) or {}
    players = llm_info.get("others_player", {}) or {}
    turn = float(info.get("turn", 0))
    units = _unit_names(info, observation)

    features = [
        count_entities(info, observation, "city"),
        count_entities(info, observation, "unit"),
        count_entities(info, observation, "others_unit"),
        count_entities(info, observation, "others_city"),
        len(players),
        turn,
        _count_with(units, ("warrior", "legion", "knight", "musketeers", "riflemen",
                            "tank", "cavalry", "archers", "phalanx", "pikemen")),
        _count_with(units, ("settlers",)),
        _count_with(units, ("workers", "engineers")),
        _count_with(units, ("explorer", "scout")),
    ]
    g = [0.25, 0.25, 0.25, 0.25, 0.0, 0.0]
    if goals_vec is not None:
        g = [
            goals_vec.expansion_weight,
            goals_vec.military_weight,
            goals_vec.tech_weight,
            goals_vec.diplomacy_weight,
            float(goals_vec.primary_rival_player_id is not None),
            float(len(goals_vec.tech_focus) > 0),
        ]
    features.extend(g)
    assert len(features) == STATE_FEATURE_DIM
    return torch.tensor(features, dtype=torch.float32)


def _unit_names(info: Dict[str, Any], observation: Any = None) -> Dict[str, Any]:
    obs = observation if isinstance(observation, dict) else {}
    if isinstance(obs.get("unit"), dict):
        names = {}
        for actor_id, rec in obs["unit"].items():
            if isinstance(rec, dict):
                names[str(actor_id)] = (
                    rec.get("type_rule_name") or rec.get("type_name") or ""
                )
        return names

    unit_section = ((info or {}).get("llm_info") or {}).get("unit", {}) or {}
    if isinstance(unit_section, dict) and isinstance(unit_section.get("unit_dict"), dict):
        return unit_section["unit_dict"]
    if isinstance(unit_section, dict):
        return {
            str(k): v.get("name", "")
            for k, v in unit_section.items()
            if isinstance(v, dict)
        }
    return {}


def _count_with(unit_dict: Dict[str, Any], kws) -> int:
    n = 0
    for k, value in unit_dict.items():
        low = f"{k} {value}".lower()
        if any(kw in low for kw in kws):
            n += 1
    return n


class SharedEncoder(nn.Module):
    """MLP encoder: STATE_FEATURE_DIM -> hidden_dim."""

    def __init__(self, hidden_dim: int = 128, feature_dim: int = STATE_FEATURE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.net(x)
