"""Goal-conditioned role policies linking LLM goals to tensor actions."""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from civrealm.civ_team.nn.set_transformer import CivSetEncoder, gather_entities
from civrealm.civ_team.nn.action_embedder import ActionTextEncoder, ActionScorer
from civrealm.civ_team.nn.communication import (
    RoleMessageHead,
    read_comm_vector,
    snapshot_comm_vec,
)
from civrealm.civ_team.nn.goal_features import (
    GOAL_FEATURE_DIM,
    SCALAR_FEATURE_DIM,
    encode_goal,
    scalar_feats,
)
from civrealm.civ_team.nn.policy_eval import (
    evaluate_batch_distribution as _evaluate_batch_distribution,
    evaluate_one,
)
from civrealm.civ_team.nn.recording import current_policy_recorder
from civrealm.civ_team.nn.team_features import team_features_from_ctx


class GoalConditionedPolicy(nn.Module):
    """Set-transformer state encoder + goal embedding + action-text scorer."""
    def __init__(self,
                 d_model: int = 64,
                 n_heads: int = 4,
                 n_layers: int = 2,
                 role_name: str = "",
                 comm_dim: int = 0):
        super().__init__()
        self.d_model = d_model
        self.role_name = role_name
        self.comm_dim = int(comm_dim)
        self.state_enc = CivSetEncoder(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers,
            scalar_dim=SCALAR_FEATURE_DIM,
        )
        self.goal_enc = nn.Sequential(
            nn.Linear(GOAL_FEATURE_DIM, d_model), nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        if self.comm_dim > 0:
            self.comm_enc = nn.Sequential(
                nn.Linear(self.comm_dim, d_model), nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.message_head = RoleMessageHead(d_model, self.comm_dim)
            fuse_dim = 3 * d_model
        else:
            self.comm_enc = None
            self.message_head = None
            fuse_dim = 2 * d_model
        self.fuse = nn.Sequential(
            nn.Linear(fuse_dim, d_model), nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.action_enc = ActionTextEncoder(d_model=d_model)
        self.scorer = ActionScorer(d_model=d_model)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1),
        )

    def _encode_with_goal(self, obs, info, goal_vec: torch.Tensor,
                          comm_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        info = info or {}
        u = [gather_entities(info, obs, "unit")]
        c = [gather_entities(info, obs, "city")]
        eu = [gather_entities(info, obs, "others_unit")]
        ec = [gather_entities(info, obs, "others_city")]
        scalars = scalar_feats(info, obs).unsqueeze(0)
        state = self.state_enc(u, c, eu, ec, scalars)
        goal = self.goal_enc(goal_vec.unsqueeze(0))
        parts = [state, goal]
        if self.comm_dim > 0:
            if comm_vec is None:
                comm_vec = torch.zeros(self.comm_dim, dtype=torch.float32)
            comm = self.comm_enc(comm_vec.to(state.device).float().unsqueeze(0))
            parts.append(comm)
        return self.fuse(torch.cat(parts, dim=-1)).squeeze(0)

    def _encode_with_goal_batch(self, snaps: Sequence[Dict[str, Any]]) -> torch.Tensor:
        if not snaps:
            return torch.zeros(0, self.d_model, device=next(self.parameters()).device)
        infos = [dict(snap.get("info") or {}) for snap in snaps]
        obs = [snap.get("obs") for snap in snaps]
        units = [gather_entities(info, ob, "unit") for info, ob in zip(infos, obs)]
        cities = [gather_entities(info, ob, "city") for info, ob in zip(infos, obs)]
        enemies_u = [gather_entities(info, ob, "others_unit") for info, ob in zip(infos, obs)]
        enemies_c = [gather_entities(info, ob, "others_city") for info, ob in zip(infos, obs)]
        scalars = torch.stack([scalar_feats(info, ob) for info, ob in zip(infos, obs)])
        scalars = scalars.to(next(self.parameters()).device)
        state = self.state_enc(units, cities, enemies_u, enemies_c, scalars)
        goals = torch.stack([snap["goal_vec"].to(state.device) for snap in snaps])
        goal = self.goal_enc(goals)
        parts = [state, goal]
        if self.comm_dim > 0:
            comm_rows = [
                snapshot_comm_vec(snap, self.comm_dim).to(state.device)
                for snap in snaps
            ]
            parts.append(self.comm_enc(torch.stack(comm_rows).float()))
        return self.fuse(torch.cat(parts, dim=-1))

    def encode(self, ctx) -> torch.Tensor:
        comm_vec = (
            read_comm_vector(ctx.blackboard, self.role_name, self.comm_dim)
            if self.comm_dim > 0 else None
        )
        return self._encode_with_goal(
            ctx.observation, ctx.info,
            encode_goal(ctx.blackboard.goals),
            comm_vec=comm_vec,
        )

    def forward(self, ctx, legal: List[str]
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(ctx)                       # (d,)
        a_embs = self.action_enc.encode_actions(legal)  # (N, d)
        logits = self.scorer(h, a_embs).squeeze(0) # (N,)
        value = self.value_head(h)                 # (1,)
        return h, logits, value

    def value_only(self, obs, info, goal_vec: torch.Tensor) -> torch.Tensor:
        h = self._encode_with_goal(obs, info, goal_vec)
        return self.value_head(h).squeeze()

    def evaluate(self, snap: Dict[str, Any]
                 ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-run one stored rollout snapshot under current parameters."""
        return evaluate_one(self, snap)

    def evaluate_batch(self, snaps: Sequence[Dict[str, Any]]
                       ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-run snapshots sharing one legal-action list under current params."""
        log_probs, entropies, values, _ = self.evaluate_batch_distribution(snaps)
        return log_probs, entropies, values

    def evaluate_batch_distribution(self, snaps: Sequence[Dict[str, Any]]
                                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return selected log-probs plus full log distribution for regularizers."""
        return _evaluate_batch_distribution(self, snaps)

    def act(self, ctx, legal: List[str], deterministic: bool = False, recorder=None
            ) -> Tuple[Optional[str], float]:
        if not legal:
            return None, 0.0
        h, logits, value = self.forward(ctx, legal)
        log_softmax = F.log_softmax(logits, dim=-1)
        probs = F.softmax(logits, dim=-1)
        if deterministic:
            idx = int(torch.argmax(logits).item())
        else:
            idx = int(torch.multinomial(probs, 1).item())
        log_prob = log_softmax[idx]
        holder = getattr(self, "_last_log_prob", None)
        if isinstance(holder, list):
            holder.append(log_prob)
        recorder = recorder or current_policy_recorder() or getattr(self, "_recorder", None)
        if callable(recorder):
            entropy = -(probs * log_softmax).sum()
            recorder({
                "obs": _snapshot_copy(ctx.observation),
                "info": _snapshot_copy(ctx.info),
                "goal_vec": encode_goal(ctx.blackboard.goals).detach().clone(),
                "comm_vec": (
                    read_comm_vector(ctx.blackboard, self.role_name, self.comm_dim).detach().clone()
                    if self.comm_dim > 0 else torch.zeros(0)
                ),
                "team_features": team_features_from_ctx(ctx, self.role_name).detach().clone(),
                "role_name": self.role_name,
                "legal": list(legal),
                "action_idx": idx,
                "old_log_prob": log_prob.detach(),
                "old_value": value.squeeze().detach(),
                "old_entropy": entropy.detach(),
            })
        if self.message_head is not None and hasattr(ctx.blackboard, "publish_learned_message"):
            msg = self.message_head(h.detach())
            ctx.blackboard.publish_learned_message(
                self.role_name or "policy",
                msg.detach().cpu().tolist(),
            )
        score = float(torch.sigmoid(logits[idx]).item())
        return legal[idx], score

    def act_unit(self, ctx, actor_id, legal):
        return self.act(ctx, legal)

    def act_city(self, ctx, city_id, legal):
        return self.act(ctx, legal)


def _snapshot_copy(value: Any) -> Any:
    """Freeze rollout state so PPO replay matches the sampled decision surface."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return value
