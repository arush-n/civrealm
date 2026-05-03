"""Per-turn strategist cache for low-VRAM every-step LLM runs."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.runtime.domain_model.state_summary import count_entities


@dataclass
class StrategistTurnCache:
    """Cache one high-level LLM plan across repeated decisions in a turn."""

    enabled: bool = False
    _key: Optional[str] = None
    _goal: Optional[GoalVector] = None

    @classmethod
    def from_env(cls) -> "StrategistTurnCache":
        return cls(enabled=_env_bool("CIVTEAM_STRATEGIST_TURN_CACHE", False))

    def get(self, ctx: Any) -> Optional[GoalVector]:
        if not self.enabled:
            return None
        key = strategist_turn_signature(ctx)
        if key == self._key and self._goal is not None:
            ctx.blackboard.bump("llm.cache_hit.strategist")
            ctx.blackboard.bump("llm.cache.hit.strategist")
            return copy_goal(self._goal)
        ctx.blackboard.bump("llm.cache.miss.strategist")
        return None

    def put(self, ctx: Any, goal: GoalVector) -> None:
        if not self.enabled:
            return
        self._key = strategist_turn_signature(ctx)
        self._goal = copy_goal(goal.normalized())
        ctx.blackboard.bump("llm.cache_store.strategist")


def strategist_turn_signature(ctx: Any) -> str:
    """Return a strategic-state signature for one high-level plan per turn.

    The strategist sets doctrine, not per-actor tactics. Reusing the same LLM
    goal within a turn is intentional because unit/city actions can change
    counts several times before Freeciv advances the year. Contact/threat state
    still participates so a newly visible crisis can force a new plan.
    """
    info = ctx.info or {}
    bb = ctx.blackboard
    relations = getattr(bb, "foreign_relations", {}) or {}
    enemy_units = count_entities(info, ctx.observation, "others_unit")
    enemy_cities = count_entities(info, ctx.observation, "others_city")
    max_threat = max((_relation_threat(relation) for relation in relations.values()), default=0.0)
    payload = {
        "turn": _safe_int(info.get("turn", getattr(bb, "turn", 0))),
        "my_player_id": info.get("my_player_id", getattr(bb, "civ_id", None)),
        "enemy_contact": bool(enemy_units or enemy_cities),
        "threat_bucket": int(max(0.0, min(1.0, max_threat)) * 4),
        "relations": [
            _relation_row(player_id, relation)
            for player_id, relation in sorted(
                relations.items(), key=lambda item: str(item[0])
            )
        ],
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def copy_goal(goal: GoalVector) -> GoalVector:
    return GoalVector(
        expansion_weight=goal.expansion_weight,
        military_weight=goal.military_weight,
        tech_weight=goal.tech_weight,
        diplomacy_weight=goal.diplomacy_weight,
        primary_rival_player_id=goal.primary_rival_player_id,
        tech_focus=list(goal.tech_focus),
        build_focus=list(goal.build_focus),
        stance=dict(goal.stance),
        notes=goal.notes,
    )


def _relation_row(player_id: Any, relation: Any) -> Mapping[str, Any]:
    if isinstance(relation, Mapping):
        return {
            "player_id": player_id,
            "threat": round(float(relation.get("threat", 0.0)), 2),
            "trust": round(float(relation.get("trust", 0.0)), 2),
            "stance": relation.get("stance", "unknown"),
        }
    return {
        "player_id": player_id,
        "threat": round(float(getattr(relation, "threat", 0.0)), 2),
        "trust": round(float(getattr(relation, "trust", 0.0)), 2),
        "stance": getattr(relation, "stance", "unknown"),
    }


def _relation_threat(relation: Any) -> float:
    value = relation.get("threat", 0.0) if isinstance(relation, Mapping) else getattr(relation, "threat", 0.0)
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
