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


GOAL_FEATURE_DIM = 16


def encode_goal(goal: Optional[GoalVector]) -> torch.Tensor:
    g = goal or GoalVector()
    notes = (g.notes or "").lower()
    v = [
        g.expansion_weight, g.military_weight, g.tech_weight, g.diplomacy_weight,
        float(g.primary_rival_player_id is not None),
        float(g.primary_rival_player_id or 0) / 32.0,
        min(len(g.tech_focus), 8) / 8.0,
        min(len(g.build_focus), 8) / 8.0,
        min(len(g.stance), 8) / 8.0,
        float(any(s == "war" for s in g.stance.values())),
        float(any(s in ("peace", "alliance") for s in g.stance.values())),
        float(any(s == "trade" for s in g.stance.values())),
        float("expansion" in notes or "settle" in notes),
        float("milit" in notes or "defense" in notes or "attack" in notes),
        float("tech" in notes or "research" in notes),
        float("trade" in notes or "diploma" in notes),
    ]
    return torch.tensor(v, dtype=torch.float32)


SCALAR_FEATURE_DIM = 20


def _llm(info: Dict[str, Any]) -> Dict[str, Any]:
    return (info or {}).get("llm_info") or {}


def _city_total(cities: Dict[str, Any], key: str) -> float:
    bag = cities.get("city_dict", cities) if isinstance(cities, dict) else {}
    return float(sum((c.get(key) or 0) if isinstance(c, dict) else 0
                      for c in bag.values()))


def _unit_mix(units: Dict[str, Any]) -> Dict[str, float]:
    bag = units.get("unit_dict", units) if isinstance(units, dict) else {}
    mix = {"military": 0.0, "settler": 0.0, "worker": 0.0, "naval": 0.0,
           "scout": 0.0, "other": 0.0}
    mil_kw = ("warrior", "phalanx", "legion", "horsemen", "chariot", "archers",
              "catapult", "knights", "pikemen", "musketeers", "riflemen",
              "cannon", "cavalry", "dragoons", "artillery", "tank", "marines")
    nav_kw = ("trireme", "caravel", "frigate", "ironclad", "destroyer",
              "cruiser", "battleship", "submarine", "transport")
    for rec in bag.values():
        name = ""
        if isinstance(rec, dict):
            name = str(rec.get("name") or rec.get("type") or "").lower()
        elif isinstance(rec, str):
            name = rec.lower()
        if any(k in name for k in mil_kw):
            mix["military"] += 1.0
        elif any(k in name for k in nav_kw):
            mix["naval"] += 1.0
        elif "settler" in name:
            mix["settler"] += 1.0
        elif "worker" in name or "engineer" in name:
            mix["worker"] += 1.0
        elif "scout" in name or "explor" in name:
            mix["scout"] += 1.0
        else:
            mix["other"] += 1.0
    return mix


def scalar_feats(info: Dict[str, Any]) -> torch.Tensor:
    llm = _llm(info)
    turn = float(info.get("turn", 0))
    cities = llm.get("city", {}) or {}
    units = llm.get("unit", {}) or {}
    others_units = llm.get("others_unit", {}) or {}
    others_cities = llm.get("others_city", {}) or {}
    others_players = llm.get("others_player", {}) or {}
    player = llm.get("player", {}) or {}

    n_cities = len(cities.get("city_dict", cities) or {})
    n_units = len(units.get("unit_dict", units) or {})
    n_e_units = len(others_units)
    n_e_cities = len(others_cities)
    n_players = len(others_players)

    gold = float(player.get("gold", 0) or 0)
    science = float(player.get("science", 0) or player.get("bulbs", 0) or 0)
    income = float(player.get("net_income", 0) or 0)
    score = float(player.get("score", 0) or 0)

    pop_total = _city_total(cities, "size") or _city_total(cities, "population")
    prod_total = _city_total(cities, "shield_surplus") or _city_total(cities, "prod")

    war_count = sum(1 for p in others_players.values()
                     if isinstance(p, dict) and
                     str(p.get("diplomatic_state", "")).lower() == "war")
    peace_count = sum(1 for p in others_players.values()
                      if isinstance(p, dict) and
                      str(p.get("diplomatic_state", "")).lower() in ("peace", "alliance"))

    mix = _unit_mix(units)
    threat = float(n_e_units) / max(float(n_units), 1.0)

    # Turn phase: 0=ancient(<50), 0.5=mid(50-150), 1=late(>=150).
    phase = 0.0 if turn < 50 else (0.5 if turn < 150 else 1.0)

    feats = [
        turn / 200.0,
        float(n_cities), float(n_units),
        float(n_e_cities), float(n_e_units), float(n_players),
        gold / 1000.0, science / 100.0, income / 100.0, score / 1000.0,
        pop_total / 50.0, prod_total / 50.0,
        float(war_count), float(peace_count),
        threat, phase,
        mix["military"], mix["settler"], mix["worker"], mix["naval"],
    ]
    return torch.tensor(feats[:SCALAR_FEATURE_DIM], dtype=torch.float32)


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
