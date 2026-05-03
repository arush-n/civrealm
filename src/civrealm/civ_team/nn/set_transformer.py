"""Set-transformer encoder over units / cities / others.

Replaces the 16-feature MLP summary with proper attention over variable-length
entity sets. Inspired by (and a simplification of) the tensor_agents baseline's
TransformerEncoder; we drop batch-norm ConvNet map branch for now since not
every env exposes a rasterized map through LLMWrapper.

Input: dicts from LLMWrapper info['llm_info'] (or raw observation if that's
what your policy wants). We build per-entity feature vectors on the fly and
mask padding.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


ENTITY_FEATURE_DIM = 12


def _entity_feats(rec: Dict[str, Any]) -> List[float]:
    """Extract a small uniform feature vector from an LLMWrapper entity record."""
    get = lambda k, d=0.0: float(rec.get(k, d)) if isinstance(rec.get(k, d), (int, float)) else d
    return [
        get("x"), get("y"),
        get("hp", 1.0), get("moves_left", 0.0),
        get("owner", -1.0), get("type_id", -1.0),
        get("size", 0.0), get("food_stock", 0.0),
        get("shield_stock", 0.0), get("science", 0.0),
        get("gold", 0.0), get("luxury", 0.0),
    ][:ENTITY_FEATURE_DIM]


def gather_entities(info: Dict[str, Any], observation: Any = None,
                    kind: str = "unit") -> List[List[float]]:
    obs = observation if isinstance(observation, dict) else {}
    if isinstance(obs.get(kind), dict):
        return [_entity_feats(rec) for rec in obs[kind].values()
                if isinstance(rec, dict)]
    if kind.startswith("others_"):
        raw_kind = kind.replace("others_", "", 1)
        if isinstance(obs.get(raw_kind), dict):
            own_player_id = (info or {}).get("my_player_id")
            return [
                _entity_feats(rec)
                for rec in obs[raw_kind].values()
                if isinstance(rec, dict)
                and rec.get("owner", rec.get("player_id")) != own_player_id
            ]
    llm_info = (info or {}).get("llm_info", {}) or {}
    section = llm_info.get(kind, {}) or {}
    inner = section.get(f"{kind}_dict", section) if isinstance(section, dict) else {}
    out = []
    if isinstance(inner, dict):
        for v in inner.values():
            if isinstance(v, dict):
                out.append(_entity_feats(v))
    return out


class SetTransformer(nn.Module):
    """One attention block over an entity set; returns a pooled embedding."""

    def __init__(self, d_in: int = ENTITY_FEATURE_DIM, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.embed = nn.Linear(d_in, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.d_model = d_model

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, N, d_in); pad_mask: (B, N) True where padded.
        h = self.embed(x)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        # Mean-pool over non-pad positions.
        keep = (~pad_mask).unsqueeze(-1).float()
        summed = (h * keep).sum(dim=1)
        denom = keep.sum(dim=1).clamp(min=1.0)
        return summed / denom  # (B, d_model)


def pad_entities(list_of_vecs: List[List[List[float]]],
                 max_n: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length entity sets to (B, max_n, d). Returns (x, pad_mask)."""
    B = len(list_of_vecs)
    d = ENTITY_FEATURE_DIM
    x = torch.zeros(B, max_n, d, dtype=torch.float32)
    mask = torch.ones(B, max_n, dtype=torch.bool)  # True = pad
    # Flatten all (b, i, vec) entries into one Python list, then create one
    # tensor per batch row to avoid per-entity torch.tensor() construction.
    for b, vecs in enumerate(list_of_vecs):
        n = min(len(vecs), max_n)
        if n == 0:
            continue
        # Build one (n, d) Python matrix with right-padded/truncated rows.
        rows = [
            (v[:d] + [0.0] * (d - len(v))) if len(v) < d else v[:d]
            for v in vecs[:n]
        ]
        x[b, :n] = torch.tensor(rows, dtype=torch.float32)
        mask[b, :n] = False
    return x, mask


class CivSetEncoder(nn.Module):
    """Encodes (units, cities, others_unit, others_city, scalars) into one embedding."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
                 scalar_dim: int = 6, max_entities: int = 64):
        super().__init__()
        self.d_model = d_model
        self.max_entities = max_entities
        self.units = SetTransformer(d_model=d_model, n_heads=n_heads, n_layers=n_layers)
        self.cities = SetTransformer(d_model=d_model, n_heads=n_heads, n_layers=n_layers)
        self.enemies_u = SetTransformer(d_model=d_model, n_heads=n_heads, n_layers=n_layers)
        self.enemies_c = SetTransformer(d_model=d_model, n_heads=n_heads, n_layers=n_layers)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )
        self.fuse = nn.Sequential(
            nn.Linear(5 * d_model, d_model), nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(self,
                units_vecs: List[List[List[float]]],
                cities_vecs: List[List[List[float]]],
                eu_vecs: List[List[List[float]]],
                ec_vecs: List[List[List[float]]],
                scalars: torch.Tensor) -> torch.Tensor:
        u, um = pad_entities(units_vecs, self.max_entities)
        c, cm = pad_entities(cities_vecs, self.max_entities)
        eu, eum = pad_entities(eu_vecs, self.max_entities)
        ec, ecm = pad_entities(ec_vecs, self.max_entities)
        dev = scalars.device
        hu = self.units(u.to(dev), um.to(dev))
        hc = self.cities(c.to(dev), cm.to(dev))
        heu = self.enemies_u(eu.to(dev), eum.to(dev))
        hec = self.enemies_c(ec.to(dev), ecm.to(dev))
        hs = self.scalar_mlp(scalars)
        fused = torch.cat([hu, hc, heu, hec, hs], dim=-1)
        return self.fuse(fused)
