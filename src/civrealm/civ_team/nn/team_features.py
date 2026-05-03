"""Team-level features for centralized critics and routing models."""
from __future__ import annotations

from typing import Any, Dict, Mapping

import torch

from civrealm.civ_team.runtime.domain_model.state_summary import count_entities


ROLE_NAMES = ("strategist", "diplomat", "science", "engineer", "governor", "military", "economy")
TEAM_FEATURE_DIM = 24


def team_features_from_ctx(ctx: Any, role_name: str = "") -> torch.Tensor:
    bb = ctx.blackboard
    goal = getattr(bb, "goals", None)
    goal_dict = goal.as_dict() if hasattr(goal, "as_dict") else {}
    return _pad([
        float((ctx.info or {}).get("turn", getattr(bb, "turn", 0)) or 0) / 200.0,
        float(count_entities(ctx.info or {}, ctx.observation, "city")),
        float(count_entities(ctx.info or {}, ctx.observation, "unit")),
        float(count_entities(ctx.info or {}, ctx.observation, "others_unit")),
        float(count_entities(ctx.info or {}, ctx.observation, "others_city")),
        float(goal_dict.get("expansion", 0.0) or 0.0),
        float(goal_dict.get("military", 0.0) or 0.0),
        float(goal_dict.get("tech", 0.0) or 0.0),
        float(goal_dict.get("diplomacy", 0.0) or 0.0),
        float((getattr(bb, "fronts", {}) or {}).get("max_threat", 0.0) or 0.0),
        float((getattr(bb, "plan_ledger", {}) or {}).get("active_count", 0.0) or 0.0),
        float(len((getattr(bb, "latent_requests", []) or [])[-8:])),
        float((getattr(bb, "metrics", {}) or {}).get("source_action.tensor_policy", 0.0)),
        float((getattr(bb, "metrics", {}) or {}).get("source_action.heuristic", 0.0)),
        *_role_one_hot(role_name),
    ])


def team_features_from_snapshot(snapshot: Mapping[str, Any]) -> torch.Tensor:
    value = snapshot.get("team_features")
    if isinstance(value, torch.Tensor):
        return value.detach().float()
    if isinstance(value, (list, tuple)):
        return _pad([float(v) for v in value])
    info = dict(snapshot.get("info") or {})
    obs = snapshot.get("obs")
    goal_vec = snapshot.get("goal_vec")
    goal = goal_vec.detach().cpu().tolist() if isinstance(goal_vec, torch.Tensor) else []
    return _pad([
        float(info.get("turn", 0) or 0) / 200.0,
        float(count_entities(info, obs, "city")),
        float(count_entities(info, obs, "unit")),
        float(count_entities(info, obs, "others_unit")),
        float(count_entities(info, obs, "others_city")),
        *[float(v) for v in goal[:4]],
        *_role_one_hot(str(snapshot.get("role_name", ""))),
    ])


def _role_one_hot(role_name: str) -> list[float]:
    return [1.0 if role_name == name else 0.0 for name in ROLE_NAMES]


def _pad(values: list[float]) -> torch.Tensor:
    row = values[:TEAM_FEATURE_DIM]
    row.extend([0.0] * (TEAM_FEATURE_DIM - len(row)))
    return torch.tensor(row, dtype=torch.float32)
