"""Small adapters between CivRealm env shapes and CivTeam roles.

The base env exposes raw action keys in ``info["available_actions"]``. When
``LLMWrapper`` is active, ``env.step`` expects readable action names instead.
These helpers keep role code agnostic to that difference.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional

from civrealm.configs import load_config
from civrealm.freeciv.utils.language_agent_utility import make_action_list_readable


def raw_legal_actions(action_dict: Optional[Mapping[str, bool]]) -> List[str]:
    return [a for a, ok in (action_dict or {}).items() if ok]


def legal_action_names(info: Dict[str, Any],
                       ctrl_type: str,
                       actor_id: Any,
                       action_dict: Optional[Mapping[str, bool]] = None
                       ) -> List[str]:
    """Return legal actions in the action-name dialect expected by env.step."""
    action_dict = action_dict or _action_dict(info, ctrl_type, actor_id)
    raw = raw_legal_actions(action_dict)
    if not raw:
        return []

    actor = llm_actor_record(info, ctrl_type, actor_id)
    readable = actor.get("available_actions") if isinstance(actor, dict) else None
    if readable:
        return [str(a) for a in readable]

    if "llm_info" in (info or {}):
        return make_action_list_readable(raw, _llm_action_names())
    return raw


def llm_actor_record(info: Dict[str, Any],
                     ctrl_type: str,
                     actor_id: Any) -> Dict[str, Any]:
    section = ((info or {}).get("llm_info") or {}).get(ctrl_type, {}) or {}
    if not isinstance(section, dict):
        return {}
    if actor_id in section and isinstance(section[actor_id], dict):
        return section[actor_id]
    actor_key = str(actor_id)
    if actor_key in section and isinstance(section[actor_key], dict):
        return section[actor_key]
    return {}


def unit_type_name(info: Dict[str, Any],
                   observation: Any,
                   actor_id: Any) -> str:
    actor = llm_actor_record(info, "unit", actor_id)
    name = actor.get("name") if isinstance(actor, dict) else None
    if name:
        return _strip_actor_suffix(str(name), actor_id).lower()

    unit_section = ((info or {}).get("llm_info") or {}).get("unit", {}) or {}
    unit_dict = unit_section.get("unit_dict", {}) if isinstance(unit_section, dict) else {}
    for key in unit_dict or {}:
        parts = str(key).split(" ")
        if parts and parts[-1].isdigit() and _same_actor_id(parts[-1], actor_id):
            return " ".join(parts[:-1]).lower()

    obs_unit = _obs_record(observation, "unit", actor_id)
    for key in ("type_rule_name", "type_name", "name"):
        value = obs_unit.get(key) if isinstance(obs_unit, dict) else None
        if isinstance(value, str) and value:
            return value.lower()
    return ""


def count_entities(info: Dict[str, Any],
                   observation: Any,
                   field: str) -> int:
    obs = observation if isinstance(observation, dict) else {}
    if field in obs:
        value = obs.get(field)
        return len(value) if hasattr(value, "__len__") else 0
    if field.startswith("others_"):
        raw_field = field.replace("others_", "", 1)
        if isinstance(obs.get(raw_field), dict):
            own_player_id = (info or {}).get("my_player_id")
            return sum(
                1
                for rec in obs[raw_field].values()
                if isinstance(rec, dict)
                and rec.get("owner", rec.get("player_id")) != own_player_id
            )

    llm_info = (info or {}).get("llm_info") or {}
    section = llm_info.get(field, {}) if isinstance(llm_info, dict) else {}
    if not isinstance(section, dict):
        return 0

    old_key = f"{field}_dict"
    if isinstance(section.get(old_key), dict):
        return len(section[old_key])

    return sum(1 for value in section.values() if isinstance(value, dict))


def _action_dict(info: Dict[str, Any], ctrl_type: str, actor_id: Any) -> Dict[str, bool]:
    section = ((info or {}).get("available_actions") or {}).get(ctrl_type, {}) or {}
    if actor_id in section:
        return section[actor_id] or {}
    actor_key = str(actor_id)
    return section.get(actor_key, {}) or {}


def _obs_record(observation: Any, field: str, actor_id: Any) -> Dict[str, Any]:
    obs = observation if isinstance(observation, dict) else {}
    section = obs.get(field, {}) or {}
    if actor_id in section:
        return section[actor_id] or {}
    actor_key = str(actor_id)
    return section.get(actor_key, {}) or {}


def _strip_actor_suffix(name: str, actor_id: Any) -> str:
    suffix = f" {actor_id}"
    return name[:-len(suffix)] if name.endswith(suffix) else name


def _same_actor_id(left: Any, right: Any) -> bool:
    try:
        return int(left) == int(right)
    except (TypeError, ValueError):
        return str(left) == str(right)


@lru_cache(maxsize=1)
def _llm_action_names() -> Dict[str, str]:
    try:
        settings = load_config("llm_wrapper_settings.yaml")
    except Exception:
        return {}
    return settings.get("readable_action_names", {}) or {}
