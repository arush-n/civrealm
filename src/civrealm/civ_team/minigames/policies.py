"""Per-minigame tensor policy heads.

Each head wraps a `GoalConditionedPolicy` and:
  1. Extracts a fixed-length feature vector from the LLM-written
     `blackboard.channels[minigame_id]`. (LLM -> tensor wire.)
  2. Concatenates that vector into the fused state embedding before
     action scoring. So the policy's action distribution actually conditions
     on the LLM's structured guidance, not just the GoalVector axes.
  3. Optionally re-ranks legal actions by a heuristic mask derived from
     the channel (e.g. boost "attack <unit_id>" when unit_id is in
     target_priority). This is a soft prior the RL gradient can override.

This is the same architecture the v2 paper hinted at, made concrete per
minigame: a small `head` MLP per minigame on top of a shared backbone.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy


CHANNEL_FEAT_DIM = 8  # all heads emit fixed-width feature vector


def _safe_len(x) -> float:
    try:
        return float(len(x))
    except TypeError:
        return 0.0


# --- Feature extractors per minigame ---------------------------------------

def _coalition_defense_feats(channel: Dict[str, Any]) -> torch.Tensor:
    return torch.tensor([
        _safe_len(channel.get("target_priority")),
        _safe_len(channel.get("fortify_cities")),
        1.0 if channel.get("stance") == "hold" else 0.0,
        1.0 if channel.get("stance") == "counter_attack" else 0.0,
        0.0, 0.0, 0.0, 0.0,
    ], dtype=torch.float32)


def _economy_boom_feats(channel: Dict[str, Any]) -> torch.Tensor:
    bpc = channel.get("build_per_city") or {}
    return torch.tensor([
        _safe_len(bpc),
        _safe_len(channel.get("tech_focus")),
        sum(1.0 for v in bpc.values() if "Granary" in str(v)),
        sum(1.0 for v in bpc.values() if "Settlers" in str(v)),
        sum(1.0 for v in bpc.values() if "Marketplace" in str(v)),
        0.0, 0.0, 0.0,
    ], dtype=torch.float32)


def _diplomacy_trade_feats(channel: Dict[str, Any]) -> torch.Tensor:
    target = channel.get("target_player_id", -1)
    return torch.tensor([
        1.0 if isinstance(target, int) and target >= 0 else 0.0,
        float(target if isinstance(target, int) and target >= 0 else 0),
        _safe_len(channel.get("offer_terms")),
        _safe_len(channel.get("ask_terms")),
        0.0, 0.0, 0.0, 0.0,
    ], dtype=torch.float32)


def _naval_expansion_feats(channel: Dict[str, Any]) -> torch.Tensor:
    region = channel.get("landing_region") or [0, 0]
    return torch.tensor([
        float(channel.get("transport_build_city", -1) or -1),
        float(region[0] if len(region) > 0 else 0),
        float(region[1] if len(region) > 1 else 0),
        float(channel.get("settler_unit_id", -1) or -1),
        0.0, 0.0, 0.0, 0.0,
    ], dtype=torch.float32)


def _tech_race_feats(channel: Dict[str, Any]) -> torch.Tensor:
    nt = str(channel.get("next_tech", "")).lower()
    return torch.tensor([
        1.0 if "pottery" in nt else 0.0,
        1.0 if "bronze" in nt else 0.0,
        1.0 if "currency" in nt else 0.0,
        _safe_len(channel.get("build_focus")),
        0.0, 0.0, 0.0, 0.0,
    ], dtype=torch.float32)


def _full_team_feats(channel: Dict[str, Any]) -> torch.Tensor:
    w = channel.get("weights") or {}
    return torch.tensor([
        float(w.get("expansion", 0.25)), float(w.get("military", 0.25)),
        float(w.get("tech", 0.25)), float(w.get("diplomacy", 0.25)),
        _safe_len(channel.get("tech_focus")),
        _safe_len(channel.get("build_focus")),
        0.0, 0.0,
    ], dtype=torch.float32)


CHANNEL_FEATURIZERS = {
    "coalition_defense_v1": _coalition_defense_feats,
    "economy_boom_v1":      _economy_boom_feats,
    "diplomacy_trade_v1":   _diplomacy_trade_feats,
    "naval_expansion_v1":   _naval_expansion_feats,
    "tech_race_v1":         _tech_race_feats,
    "full_team_50t_v1":     _full_team_feats,
}


# --- Action prior masks per minigame ---------------------------------------
# Soft priors that bias action logits *additively* before sampling. Initialized
# small so the policy can ignore them; PPO can amplify or suppress.

def _coalition_defense_prior(channel, legal: List[str]) -> torch.Tensor:
    targets = set(str(t) for t in (channel.get("target_priority") or []))
    fortify = set(str(c) for c in (channel.get("fortify_cities") or []))
    out = torch.zeros(len(legal), dtype=torch.float32)
    for i, a in enumerate(legal):
        al = a.lower()
        if "attack" in al or "bombard" in al:
            if any(t in a for t in targets):
                out[i] += 1.0
            else:
                out[i] += 0.2
        if "fortify" in al and any(c in a for c in fortify):
            out[i] += 0.5
    return out


def _economy_boom_prior(channel, legal):
    bpc = channel.get("build_per_city") or {}
    wanted = {str(v).lower() for v in bpc.values()}
    out = torch.zeros(len(legal), dtype=torch.float32)
    for i, a in enumerate(legal):
        al = a.lower()
        if any(w in al for w in wanted):
            out[i] += 0.8
        if "granary" in al or "marketplace" in al or "aqueduct" in al:
            out[i] += 0.3
    return out


def _diplomacy_trade_prior(channel, legal):
    out = torch.zeros(len(legal), dtype=torch.float32)
    offer = {t.lower() for t in (channel.get("offer_terms") or [])}
    for i, a in enumerate(legal):
        al = a.lower().replace("_", " ")
        if "trade" in al or "treaty" in al or "meet" in al:
            out[i] += 0.5
        if any(t in al for t in offer):
            out[i] += 0.5
    return out


def _naval_expansion_prior(channel, legal):
    out = torch.zeros(len(legal), dtype=torch.float32)
    region = channel.get("landing_region") or [0, 0]
    rx, ry = region[0], region[1]
    for i, a in enumerate(legal):
        al = a.lower()
        if "trireme" in al or "caravel" in al or "transport" in al:
            out[i] += 0.6
        if "build city" in al.replace("_", " "):
            out[i] += 0.4
        if al.startswith("goto") and f"{rx}" in a and f"{ry}" in a:
            out[i] += 0.6
    return out


def _tech_race_prior(channel, legal):
    out = torch.zeros(len(legal), dtype=torch.float32)
    nt = str(channel.get("next_tech", "")).lower()
    for i, a in enumerate(legal):
        al = a.lower().replace("_", " ")
        if nt and nt in al:
            out[i] += 1.0
        if "library" in al:
            out[i] += 0.3
    return out


def _full_team_prior(channel, legal):
    return torch.zeros(len(legal), dtype=torch.float32)


CHANNEL_PRIORS = {
    "coalition_defense_v1": _coalition_defense_prior,
    "economy_boom_v1":      _economy_boom_prior,
    "diplomacy_trade_v1":   _diplomacy_trade_prior,
    "naval_expansion_v1":   _naval_expansion_prior,
    "tech_race_v1":         _tech_race_prior,
    "full_team_50t_v1":     _full_team_prior,
}


# --- Policy head -----------------------------------------------------------

class MinigamePolicyHead(nn.Module):
    """Wraps a shared GoalConditionedPolicy + minigame-specific channel head.

    Forward:
      h_state = backbone.encode(ctx)
      h_chan  = MLP(channel_feats(blackboard.channels[id]))
      h_full  = LayerNorm(h_state + h_chan)
      logits  = scorer(h_full, action_embeds) + prior_strength * prior_mask
    """

    def __init__(self,
                 minigame_id: str,
                 backbone: Optional[GoalConditionedPolicy] = None,
                 prior_strength: float = 0.5):
        super().__init__()
        if minigame_id not in CHANNEL_FEATURIZERS:
            raise KeyError(f"no featurizer for minigame {minigame_id!r}")
        self.minigame_id = minigame_id
        self.backbone = backbone or GoalConditionedPolicy()
        d = self.backbone.d_model
        self.channel_head = nn.Sequential(
            nn.Linear(CHANNEL_FEAT_DIM, d), nn.GELU(),
            nn.Linear(d, d),
        )
        self.norm = nn.LayerNorm(d)
        self.prior_strength = nn.Parameter(torch.tensor(prior_strength))

    def _channel(self, ctx) -> Dict[str, Any]:
        return ctx.blackboard.channels.get(self.minigame_id, {})

    def encode(self, ctx) -> torch.Tensor:
        h_state = self.backbone.encode(ctx)
        feats = CHANNEL_FEATURIZERS[self.minigame_id](self._channel(ctx))
        h_chan = self.channel_head(feats)
        return self.norm(h_state + h_chan)

    def forward(self, ctx, legal: List[str]
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(ctx)
        a_embs = self.backbone.action_enc.encode_actions(legal)
        logits = self.backbone.scorer(h, a_embs).squeeze(0)
        prior = CHANNEL_PRIORS[self.minigame_id](self._channel(ctx), legal)
        logits = logits + self.prior_strength * prior
        value = self.backbone.value_head(h)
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

    # Role-adapter shims so this drops into existing roles unchanged.
    def act_unit(self, ctx, actor_id, legal):
        return self.act(ctx, legal)

    def act_city(self, ctx, city_id, legal):
        return self.act(ctx, legal)
