"""State-hash cache for LLM responses.

Strategist replans slow down the hot loop. Many of them see almost-identical
state (same turn cohort, same nearby rival counts). We hash a compact state
signature and memoize the parsed response.
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from typing import Any, Callable, Dict, Mapping, Optional


class LRUCache:
    def __init__(self, capacity: int = 256):
        self.capacity = capacity
        self._d: "OrderedDict[Any, Any]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any):
        with self._lock:
            if key not in self._d:
                return None
            self._d.move_to_end(key)
            return self._d[key]

    def put(self, key: Any, value):
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            if len(self._d) > self.capacity:
                self._d.popitem(last=False)


def state_signature(info: Dict[str, Any],
                    extra: Optional[Dict[str, Any]] = None,
                    observation: Optional[Mapping[str, Any]] = None,
                    blackboard: Optional[Any] = None) -> str:
    """Compact, order-invariant signature for caching."""
    llm_info = (info or {}).get("llm_info", {}) or {}
    obs = observation if isinstance(observation, Mapping) else {}
    sig = {
        "turn_bucket": int((info or {}).get("turn", 0)) // 3,
        "n_cities": len((llm_info.get("city", {}) or {}).get("city_dict", {}) or {}),
        "n_units": len((llm_info.get("unit", {}) or {}).get("unit_dict", {}) or {}),
        "n_e_units": len(llm_info.get("others_unit", {}) or {}),
        "n_e_cities": len(llm_info.get("others_city", {}) or {}),
        "n_players": len(llm_info.get("others_player", {}) or {}),
        "obs_city_ids": _mapping_keys(obs.get("city", {})),
        "obs_unit_ids": _mapping_keys(obs.get("unit", {})),
        "obs_enemy_unit_ids": _mapping_keys(obs.get("others_unit", {})),
        "legal": _legal_signature((info or {}).get("available_actions", {})),
    }
    if blackboard is not None:
        sig.update(_blackboard_signature(blackboard))
    if extra:
        sig.update(extra)
    blob = json.dumps(sig, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()


def _mapping_keys(value: Any) -> list:
    if not isinstance(value, Mapping):
        return []
    return sorted(str(key) for key in value.keys())


def _legal_signature(available_actions: Any) -> Dict[str, Any]:
    if not isinstance(available_actions, Mapping):
        return {}
    out: Dict[str, Any] = {}
    for ctrl_type, actors in available_actions.items():
        if not isinstance(actors, Mapping):
            continue
        actor_rows = []
        for actor_id, actions in actors.items():
            if not isinstance(actions, Mapping):
                continue
            names = sorted(str(name) for name, ok in actions.items() if ok)
            actor_rows.append([str(actor_id), len(names), names[:12]])
        out[str(ctrl_type)] = sorted(actor_rows)
    return out


def _blackboard_signature(blackboard: Any) -> Dict[str, Any]:
    relations = getattr(blackboard, "foreign_relations", {}) or {}
    fronts = getattr(blackboard, "fronts", {}) or {}
    goals = getattr(blackboard, "goals", None)
    goal_dict = goals.as_dict() if hasattr(goals, "as_dict") else {}
    return {
        "goal": {
            key: goal_dict.get(key)
            for key in ("expansion", "military", "tech", "diplomacy", "primary_rival")
        },
        "goal_focus": {
            "tech": list(goal_dict.get("tech_focus") or [])[:6],
            "build": list(goal_dict.get("build_focus") or [])[:6],
        },
        "fronts": {
            key: fronts.get(key)
            for key in ("max_threat", "defense_posture", "primary_rival")
        },
        "relations": [
            [
                str(player_id),
                str(_rel_attr(rel, "diplomatic_state", "unknown")),
                str(_rel_attr(rel, "stance", "unknown")),
                round(float(_rel_attr(rel, "threat", 0.0) or 0.0), 3),
                round(float(_rel_attr(rel, "trust", 0.5) or 0.5), 3),
            ]
            for player_id, rel in sorted(relations.items(), key=lambda item: str(item[0]))
        ],
        "grounded_report_digests": {
            field: _value_digest(getattr(blackboard, field, {}) or {})
            for field in (
                "logistics_plan",
                "city_health_plan",
                "territory_plan",
                "opponent_beliefs",
                "verification_audit",
                "rollout_plan",
                "wargame_forecasts",
                "historical_doctrine",
                "world_delta",
                "doctrine_journal",
                "plan_ledger",
                "training_priorities",
                "government_plan",
                "tensor_task_board",
            )
        },
        "latent_request_digest": _value_digest(
            list(getattr(blackboard, "latent_requests", []) or [])[-8:]
        ),
        "review_digest": _value_digest(
            list(getattr(blackboard, "review_decisions", []) or [])[-8:]
        ),
        "subagent_report_digest": _value_digest({
            str(name): (row.get("report") if isinstance(row, Mapping) else row)
            for name, row in (getattr(blackboard, "subagent_reports", {}) or {}).items()
        }),
    }


def _rel_attr(obj: Any, key: str, default: Any) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _value_digest(value: Any) -> str:
    try:
        blob = json.dumps(value, sort_keys=True, default=str)
    except Exception:
        blob = repr(value)
    return hashlib.sha1(blob[:8000].encode("utf-8")).hexdigest()


def memoize(cache: LRUCache,
             sig_fn: Callable[..., str],
             call_fn: Callable[..., Any]) -> Callable[..., Any]:
    def wrapped(*args, **kwargs):
        key = sig_fn(*args, **kwargs)
        hit = cache.get(key)
        if hit is not None:
            return hit
        out = call_fn(*args, **kwargs)
        cache.put(key, out)
        return out
    return wrapped
