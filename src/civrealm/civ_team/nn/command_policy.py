"""Command-conditioned tensor executor policy.

This is the "hands and wheels" policy interface: LLM/advisor commands are
encoded as fixed features, candidate legal actions are encoded as text/category
features, and the model scores which exact Freeciv action to execute.
"""
from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from civrealm.civ_team.train.hierarchy import (
    BrainCommand,
    action_category,
    executor_features_from_record,
    executor_feature_names,
)
from civrealm.civ_team.government.context_splitter import context_for_recipient
from civrealm.civ_team.architecture.persona import persona_for_agent
from civrealm.civ_team.roles.base import unit_name_from_ctx
from civrealm.civ_team.roles.spatial_memory import unit_route_context


if torch is not None:
    class CommandConditionedExecutorPolicy(nn.Module):
        """Small MLP scorer for legal actions under a high-level command."""

        def __init__(self,
                     input_dim: Optional[int] = None,
                     hidden_dim: int = 96,
                     feature_variant: str = "v1"):
            super().__init__()
            self.feature_variant = feature_variant
            self.allow_city_tile_micro = False
            input_dim = input_dim or len(executor_feature_names(feature_variant))
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )

        def score_features(self, features: torch.Tensor) -> torch.Tensor:
            return self.net(features).squeeze(-1)

        def score_candidates(self,
                             command: BrainCommand,
                             role: str,
                             ctrl_type: str,
                             actor_id,
                             legal: Sequence[str],
                             actor_context: Optional[Dict[str, Any]] = None) -> torch.Tensor:
            rows = [
                executor_features_from_record(
                    {
                        "turn": command.turn,
                        "role": role,
                        "source": "candidate",
                        "goal": command.goal,
                        "fronts": command.fronts,
                        "strategic_flags": command.strategic_flags,
                        "environment_frame": command.environment_frame,
                        "legal_actions": list(legal),
                        "actor_context": dict(actor_context or {}),
                        "action": {
                            "ctrl_type": ctrl_type,
                            "actor_id": actor_id,
                            "action_name": action,
                        },
                    },
                    command,
                    action_category(ctrl_type, action),
                    feature_variant=self.feature_variant,
                )
                for action in legal
            ]
            x = torch.tensor(rows, dtype=torch.float32)
            return self.score_features(x)

        def act(self,
                command: BrainCommand,
                role: str,
                ctrl_type: str,
                actor_id,
                legal: Sequence[str],
                actor_context: Optional[Dict[str, Any]] = None) -> Tuple[str | None, float]:
            if not legal:
                return None, 0.0
            with torch.no_grad():
                logits = self.score_candidates(
                    command, role, ctrl_type, actor_id, legal, actor_context)
                idx = int(torch.argmax(logits).item())
                score = float(torch.sigmoid(logits[idx]).item())
            return str(legal[idx]), score
else:
    class CommandConditionedExecutorPolicy:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required for command policies")


class RoleCommandPolicyAdapter:
    """Adapt a command-conditioned executor to CivTeam role policy methods."""

    def __init__(self, policy: CommandConditionedExecutorPolicy, role: str):
        self.policy = policy
        self.role = role
        self.allow_city_tile_micro = bool(
            getattr(policy, "allow_city_tile_micro", False)
        )

    def act_unit(self, ctx: Any, actor_id: Any, legal: Sequence[str]) -> Tuple[str | None, float]:
        return self._act(
            command_from_ctx(ctx, self.role),
            "unit",
            actor_id,
            legal,
            actor_context=_unit_actor_context(ctx, actor_id, legal),
        )

    def act_city(self, ctx: Any, city_id: Any, legal: Sequence[str]) -> Tuple[str | None, float]:
        return self._act(
            command_from_ctx(ctx, self.role),
            "city",
            city_id,
            legal,
            actor_context=_city_actor_context(ctx, city_id),
        )

    def _act(self,
             command: BrainCommand,
             ctrl_type: str,
             actor_id: Any,
             legal: Sequence[str],
             *,
             actor_context: Dict[str, Any]) -> Tuple[str | None, float]:
        if _policy_accepts_actor_context(self.policy):
            return self.policy.act(
                command,
                self.role,
                ctrl_type,
                actor_id,
                legal,
                actor_context=actor_context,
            )
        return self.policy.act(
            command, self.role, ctrl_type, actor_id, legal,
        )


def command_from_ctx(ctx: Any, role: str = "unknown") -> BrainCommand:
    """Build the executor command from the live blackboard context."""
    bb = ctx.blackboard
    goal = getattr(bb, "goals", None)
    goal_dict: Dict[str, Any] = goal.as_dict() if hasattr(goal, "as_dict") else {}
    return BrainCommand(
        turn=int((ctx.info or {}).get("turn", getattr(bb, "turn", 0)) or 0),
        source="blackboard",
        goal=goal_dict,
        fronts=dict(getattr(bb, "fronts", {}) or {}),
        strategic_flags=dict(getattr(bb, "strategic_flags", {}) or {}),
        notes=str(goal_dict.get("notes", "")),
        environment_frame=dict(getattr(bb, "environment_frame", {}) or {}),
        agent_state=bb.agent_states.get(role),
        government_context=context_for_recipient(
            bb,
            role,
        ),
        office_persona=persona_for_agent(bb, role),
    )


def _city_actor_context(ctx: Any, city_id: Any) -> Dict[str, Any]:
    """Expose city-local facts to learned executors without choosing actions."""
    rec = _city_record(getattr(ctx, "observation", {}) or {}, city_id)
    out: Dict[str, Any] = {
        "actor_kind": "city",
        "city_id": city_id,
    }
    for key in (
        "name",
        "size",
        "population",
        "surplus_food",
        "prod_food",
        "surplus_shield",
        "prod_shield",
        "surplus_trade",
        "prod_trade",
        "growth_in",
        "turns_to_prod_complete",
        "prod_process",
    ):
        if key in rec:
            out[key] = rec[key]
    producing = _current_city_production(ctx, city_id)
    if producing:
        out["current_production"] = producing
    health = _city_health_report(ctx, city_id)
    if health:
        out["city_health"] = health.get("status")
        out["recommended_options"] = health.get("recommended_options", [])
        out["growth_blocked"] = bool(health.get("growth_blocked"))
        out["growth_block_reason"] = health.get("growth_block_reason")
    return out


def _unit_actor_context(ctx: Any,
                        actor_id: Any,
                        legal: Sequence[str] | None = None) -> Dict[str, Any]:
    """Expose unit-local facts to learned executors without changing actions."""
    rec = _unit_record(getattr(ctx, "observation", {}) or {}, actor_id)
    unit_name = unit_name_from_ctx(ctx, actor_id)
    unit_type = _unit_type_from_record(rec) or unit_name
    out: Dict[str, Any] = {
        "actor_kind": "unit",
        "unit_id": actor_id,
    }
    if unit_name:
        out["unit_name"] = unit_name
    if unit_type:
        out["unit_type"] = str(unit_type).lower()

    for key in (
        "x",
        "y",
        "owner",
        "home_city",
        "homecity",
        "moves_left",
        "movesleft",
        "moves",
        "health",
        "hp",
        "veteran",
        "activity",
        "type_attack_strength",
        "type_defense_strength",
        "type_move_rate",
        "type_vision_radius_sq",
        "type_worker",
        "type_can_transport",
    ):
        if key in rec:
            out[key] = rec[key]

    city_count = _environment_city_count(ctx)
    if city_count is not None:
        out["city_count"] = city_count
    out.update(unit_route_context(
        ctx,
        actor_id,
        legal or (),
        unit_name=unit_name or str(unit_type or ""),
    ))
    return out


def _unit_record(observation: Any, actor_id: Any) -> Dict[str, Any]:
    units = (observation if isinstance(observation, dict) else {}).get("unit") or {}
    rec = units.get(actor_id)
    if rec is None:
        rec = units.get(str(actor_id), {})
    return dict(rec) if isinstance(rec, dict) else {}


def _unit_type_from_record(rec: Dict[str, Any]) -> str:
    for key in ("type_rule_name", "type_name", "unit_type", "name"):
        value = rec.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _environment_city_count(ctx: Any) -> int | None:
    frame = dict(getattr(ctx.blackboard, "environment_frame", {}) or {})
    facts = frame.get("facts") if isinstance(frame.get("facts"), dict) else {}
    value = facts.get("cities") if isinstance(facts, dict) else None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _city_record(observation: Any, city_id: Any) -> Dict[str, Any]:
    cities = (observation if isinstance(observation, dict) else {}).get("city") or {}
    rec = cities.get(city_id)
    if rec is None:
        rec = cities.get(str(city_id), {})
    return dict(rec) if isinstance(rec, dict) else {}


def _current_city_production(ctx: Any, city_id: Any) -> str:
    llm_info = ((getattr(ctx, "info", {}) or {}).get("llm_info") or {})
    city_info = (llm_info.get("city") or {})
    actor = city_info.get(city_id) or city_info.get(str(city_id)) or {}
    observations = actor.get("observations", {}) if isinstance(actor, dict) else {}
    return str(observations.get("producing") or "")


def _city_health_report(ctx: Any, city_id: Any) -> Dict[str, Any]:
    plan = dict(getattr(ctx.blackboard, "city_health_plan", {}) or {})
    for report in plan.get("city_reports", []) or []:
        if str(report.get("city_id")) == str(city_id):
            out = dict(report)
            out["status"] = plan.get("status")
            return out
    return {}


def _policy_accepts_actor_context(policy: Any) -> bool:
    try:
        params = inspect.signature(policy.act).parameters
    except (TypeError, ValueError):
        return True
    return "actor_context" in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in params.values()
    )
