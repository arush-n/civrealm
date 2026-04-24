"""Goal-conditioned role policies.

The Strategist writes a GoalVector to the blackboard. Each tactical role
policy reads that vector, encodes it, and fuses it with the civ-state
embedding before scoring actions. This is how the LLM strategist actually
*shapes* RL behavior instead of just biasing the arbiter's priorities.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.nn.set_transformer import (
    CivSetEncoder, gather_entities,
)
from civrealm.civ_team.nn.action_embedder import (
    ActionTextEncoder, ActionScorer,
)


GOAL_FEATURE_DIM = 8


def encode_goal(goal: Optional[GoalVector]) -> torch.Tensor:
    g = goal or GoalVector()
    v = [
        g.expansion_weight, g.military_weight, g.tech_weight, g.diplomacy_weight,
        float(g.primary_rival_player_id is not None),
        float(bool(g.tech_focus)), float(bool(g.build_focus)),
        float(bool(g.notes)),
    ]
    return torch.tensor(v, dtype=torch.float32)


SCALAR_FEATURE_DIM = 6


def scalar_feats(info: Dict[str, Any]) -> torch.Tensor:
    llm_info = info.get("llm_info", {}) or {}
    turn = float(info.get("turn", 0))
    n_players = len(llm_info.get("others_player", {}) or {})
    return torch.tensor([
        turn, n_players, 0.0, 0.0, 0.0, 0.0,
    ][:SCALAR_FEATURE_DIM], dtype=torch.float32)


class GoalConditionedPolicy(nn.Module):
    """Set-transformer state encoder + goal embedding + action-text scorer.

    Contract expected by roles:
      policy.act(ctx, legal_actions) -> (action_name, score)
    """

    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.d_model = d_model
        self.state_enc = CivSetEncoder(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers,
            scalar_dim=SCALAR_FEATURE_DIM,
        )
        self.goal_enc = nn.Sequential(
            nn.Linear(GOAL_FEATURE_DIM, d_model), nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.fuse = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.action_enc = ActionTextEncoder(d_model=d_model)
        self.scorer = ActionScorer(d_model=d_model)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1),
        )

    # Policy forward --------------------------------------------------------
    def encode(self, ctx) -> torch.Tensor:
        info = ctx.info or {}
        obs = ctx.observation
        u = [gather_entities(info, obs, "unit")]
        c = [gather_entities(info, obs, "city")]
        eu = [gather_entities(info, obs, "others_unit")]
        ec = [gather_entities(info, obs, "others_city")]
        scalars = scalar_feats(info).unsqueeze(0)
        state = self.state_enc(u, c, eu, ec, scalars)
        goal = self.goal_enc(encode_goal(ctx.blackboard.goals).unsqueeze(0))
        return self.fuse(torch.cat([state, goal], dim=-1)).squeeze(0)

    def forward(self, ctx, legal: List[str]
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(ctx)                       # (d,)
        a_embs = self.action_enc.encode_actions(legal)  # (N, d)
        logits = self.scorer(h, a_embs).squeeze(0) # (N,)
        value = self.value_head(h)                 # (1,)
        return h, logits, value

    def act(self, ctx, legal: List[str], deterministic: bool = False
            ) -> Tuple[Optional[str], float]:
        if not legal:
            return None, 0.0
        _h, logits, _v = self.forward(ctx, legal)
        if deterministic:
            idx = int(torch.argmax(logits).item())
        else:
            probs = F.softmax(logits, dim=-1)
            idx = int(torch.multinomial(probs, 1).item())
        log_prob = F.log_softmax(logits, dim=-1)[idx]
        holder = getattr(self, "_last_log_prob", None)
        if isinstance(holder, list):
            holder.append(log_prob)
        score = float(torch.sigmoid(logits[idx]).item())
        return legal[idx], score

    # Role adapters (so this policy drops into existing roles) --------------
    def act_unit(self, ctx, actor_id, legal):
        return self.act(ctx, legal)

    def act_city(self, ctx, city_id, legal):
        return self.act(ctx, legal)
