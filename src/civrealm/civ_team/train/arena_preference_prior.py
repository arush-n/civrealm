"""Training-only priors distilled from extracted arena reward learning.

Arena policies learn abstract role actions such as ``settle_city`` or
``build_settler``. This module converts those learned preferences into soft
Freeciv action-category priors for offline teacher relabeling. It is
intentionally not a runtime controller.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

from pydantic import BaseModel, Field

from civrealm.civ_team.train.hierarchy import action_category


ARENA_ACTION_CATEGORY_CROSSWALK: Dict[str, Dict[str, Dict[str, float]]] = {
    "engineer": {
        "settle_city": {"settlement": 1.00, "exploration": 0.25},
        "road_network": {"infrastructure": 0.85},
        "improve_land": {"infrastructure": 0.70},
    },
    "governor": {
        "build_settler": {"city_growth": 1.00},
        "grow_city": {"city_growth": 0.75},
        "build_unit": {"city_military": 0.85, "defense": 0.45},
        "build_market": {"city_economy": 0.75},
        "build_library": {"city_economy": 0.65, "research": 0.35},
    },
    "military": {
        "defend": {"defense": 1.00},
        "attack": {"defense": 0.50, "city_military": 0.50},
        "raid": {"defense": 0.35, "city_military": 0.55},
    },
    "science": {
        "research": {"research": 1.00},
        "build_library": {"city_economy": 0.55, "research": 0.65},
    },
    "diplomat": {
        "offer_peace": {"diplomacy": 1.00},
        "denounce": {"diplomacy": 0.60},
        "demand_tribute": {"diplomacy": 0.55},
    },
}


class ArenaRolePreference(BaseModel):
    role: str
    objective_id: str = "score_delta"
    quest_reward_delta: float = 0.0
    confidence: float = 0.0
    action_weights: Dict[str, float] = Field(default_factory=dict)
    category_weights: Dict[str, float] = Field(default_factory=dict)


class ArenaPreferencePrior(BaseModel):
    """Soft role/category prior derived from arena reward reports."""

    kind: str = "civteam.arena_preference_prior.v1"
    source_paths: list[str] = Field(default_factory=list)
    roles: Dict[str, ArenaRolePreference] = Field(default_factory=dict)

    def action_score(self,
                     role: str,
                     ctrl_type: Any,
                     action_name: str,
                     *,
                     actor_context: Mapping[str, Any] | None = None) -> float:
        """Return a soft preference score for a legal Freeciv action."""

        preference = self.roles.get(str(role))
        if preference is None:
            return 0.0
        category = action_category(ctrl_type, action_name)
        score = float(preference.category_weights.get(category, 0.0))
        score += _direct_action_bonus(preference.action_weights, ctrl_type, action_name, actor_context)
        return max(0.0, min(1.0, score * max(0.0, preference.confidence)))


def build_arena_preference_prior(paths: Iterable[str | Path],
                                 *,
                                 min_quest_reward_delta: float = 0.0) -> ArenaPreferencePrior:
    """Build a role/category prior from one or more arena training reports."""

    source_paths = [str(path) for path in paths]
    prior = ArenaPreferencePrior(source_paths=source_paths)
    for path in source_paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for role, payload in _iter_role_payloads(data):
            role_pref = _role_preference(role, payload, min_quest_reward_delta)
            if role_pref is None:
                continue
            prior.roles[role] = _merge_role_preferences(prior.roles.get(role), role_pref)
    return prior


def _iter_role_payloads(data: Mapping[str, Any]) -> Iterable[tuple[str, Mapping[str, Any]]]:
    roles = data.get("roles")
    if isinstance(roles, Mapping):
        for role, payload in roles.items():
            if isinstance(payload, Mapping):
                yield str(role), payload
        return
    config = data.get("config") if isinstance(data.get("config"), Mapping) else {}
    role = str(config.get("role") or data.get("role") or "")
    if role:
        yield role, data


def _role_preference(role: str,
                     payload: Mapping[str, Any],
                     min_quest_reward_delta: float) -> ArenaRolePreference | None:
    evaluation = (
        payload.get("full_civ_evaluation")
        if isinstance(payload.get("full_civ_evaluation"), Mapping)
        else payload
    )
    learned_counts = _float_counts(
        evaluation.get("learned_action_counts")
        or payload.get("learned_action_counts")
        or payload.get("action_counts")
        or {}
    )
    baseline_counts = _float_counts(evaluation.get("baseline_action_counts") or payload.get("baseline_action_counts") or {})
    quest_delta = _float(
        evaluation.get("quest_reward_delta", payload.get("quest_reward_delta", 0.0)),
        0.0,
    )
    if quest_delta < float(min_quest_reward_delta) or not learned_counts:
        return None
    improved = {
        action: max(0.0, count - baseline_counts.get(action, 0.0))
        for action, count in learned_counts.items()
    }
    if not any(improved.values()):
        improved = learned_counts
    action_weights = _normalize_counts(improved)
    category_weights = _category_weights(role, action_weights)
    objective_id = str(
        payload.get("objective_id")
        or (payload.get("config") or {}).get("objective_id")
        or "score_delta"
    )
    return ArenaRolePreference(
        role=role,
        objective_id=objective_id,
        quest_reward_delta=quest_delta,
        confidence=_confidence(quest_delta),
        action_weights=action_weights,
        category_weights=category_weights,
    )


def _category_weights(role: str, action_weights: Mapping[str, float]) -> Dict[str, float]:
    crosswalk = ARENA_ACTION_CATEGORY_CROSSWALK.get(role, {})
    out: Dict[str, float] = {}
    for action, action_weight in action_weights.items():
        for category, category_weight in crosswalk.get(action, {}).items():
            out[category] = out.get(category, 0.0) + float(action_weight) * float(category_weight)
    peak = max(out.values(), default=1.0)
    return {category: value / peak for category, value in out.items()}


def _merge_role_preferences(existing: ArenaRolePreference | None,
                            incoming: ArenaRolePreference) -> ArenaRolePreference:
    if existing is None:
        return incoming
    total_conf = max(existing.confidence + incoming.confidence, 1e-6)
    return ArenaRolePreference(
        role=incoming.role,
        objective_id=incoming.objective_id,
        quest_reward_delta=max(existing.quest_reward_delta, incoming.quest_reward_delta),
        confidence=max(existing.confidence, incoming.confidence),
        action_weights=_weighted_merge(existing.action_weights, incoming.action_weights, existing.confidence, incoming.confidence, total_conf),
        category_weights=_weighted_merge(existing.category_weights, incoming.category_weights, existing.confidence, incoming.confidence, total_conf),
    )


def _weighted_merge(a: Mapping[str, float],
                    b: Mapping[str, float],
                    aw: float,
                    bw: float,
                    total: float) -> Dict[str, float]:
    keys = set(a) | set(b)
    return {
        key: (float(a.get(key, 0.0)) * aw + float(b.get(key, 0.0)) * bw) / total
        for key in keys
    }


def _direct_action_bonus(action_weights: Mapping[str, float],
                         ctrl_type: Any,
                         action_name: str,
                         actor_context: Mapping[str, Any] | None) -> float:
    norm = _normalize(action_name)
    ctrl = str(ctrl_type or "")
    actor_text = _normalize(" ".join(str(v) for v in (actor_context or {}).values()))
    bonus = 0.0
    if ctrl == "unit" and "build city" in norm:
        bonus += 0.35 * float(action_weights.get("settle_city", 0.0))
    if ctrl == "city" and "settlers" in norm:
        bonus += 0.35 * float(action_weights.get("build_settler", 0.0))
    if ctrl == "unit" and "move" in norm and "settler" in actor_text:
        bonus += 0.20 * float(action_weights.get("settle_city", 0.0))
    if any(k in norm for k in ("road", "irrigation", "mine", "cultivate", "plant")):
        bonus += 0.25 * max(
            float(action_weights.get("road_network", 0.0)),
            float(action_weights.get("improve_land", 0.0)),
        )
    return bonus


def _normalize_counts(counts: Mapping[str, Any]) -> Dict[str, float]:
    values = _float_counts(counts)
    total = sum(max(0.0, value) for value in values.values())
    if total <= 0.0:
        return {}
    return {key: max(0.0, value) / total for key, value in values.items()}


def _float_counts(counts: Mapping[str, Any]) -> Dict[str, float]:
    return {str(key): _float(value, 0.0) for key, value in counts.items()}


def _confidence(quest_delta: float) -> float:
    return max(0.0, min(1.0, math.log1p(max(0.0, quest_delta)) / math.log(12.0)))


def _normalize(value: Any) -> str:
    return str(value or "").lower().replace("_", " ").replace("-", " ")


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
