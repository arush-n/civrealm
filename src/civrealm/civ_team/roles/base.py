"""Role interface."""
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.runtime.domain_model.state_summary import (
    legal_action_names as _legal_action_names,
    raw_legal_actions,
    unit_type_name,
)


@dataclass
class RoleContext:
    observation: Any
    info: Dict[str, Any]
    blackboard: TeamBlackboard
    already_planned_actors: set
    allowed_action_sources: Optional[set] = None
    legal_cache: Dict = None  # populated lazily by legal_actions_for

    def __post_init__(self):
        if self.legal_cache is None:
            self.legal_cache = {}


class BaseRole:
    name: str = "base"
    base_priority: float = 1.0
    handles_ctrl_types: Optional[List[str]] = None  # None = all

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        pass

    def handles(self, ctrl_type: str) -> bool:
        return self.handles_ctrl_types is None or ctrl_type in self.handles_ctrl_types


def unit_name_for(llm_info_unit: Dict[str, Any], actor_id: int) -> str:
    """Resolve a unit type name from old or LLMWrapper-style unit info."""
    if actor_id in (llm_info_unit or {}):
        rec = llm_info_unit[actor_id]
        if isinstance(rec, dict) and rec.get("name"):
            name = str(rec["name"])
            suffix = f" {actor_id}"
            if name.endswith(suffix):
                name = name[:-len(suffix)]
            return name.lower()
    unit_dict = (llm_info_unit or {}).get("unit_dict", {}) or {}
    for k in unit_dict:
        parts = k.split(" ")
        if parts and parts[-1].isdigit() and int(parts[-1]) == actor_id:
            return " ".join(parts[:-1]).lower()
    return ""


def legal_actions(action_dict: Dict[str, bool]) -> List[str]:
    return raw_legal_actions(action_dict)


def legal_actions_for(ctx: RoleContext, ctrl_type: str, actor_id: int,
                      action_dict: Dict[str, bool]) -> List[str]:
    key = (ctrl_type, actor_id)
    cached = ctx.legal_cache.get(key)
    if cached is not None:
        return cached
    out = _legal_action_names(ctx.info, ctrl_type, actor_id, action_dict)
    ctx.legal_cache[key] = out
    return out


def action_source_allowed(ctx: RoleContext, source: str) -> bool:
    """Return whether this role may emit an env proposal from ``source``."""
    allowed = _allowed_sources(ctx.allowed_action_sources)
    if allowed is None or str(source) in allowed:
        return True
    ctx.blackboard.bump(f"proposal.suppressed_source.{source}")
    return False


def unit_name_from_ctx(ctx: RoleContext, actor_id: int) -> str:
    return unit_type_name(ctx.info, ctx.observation, actor_id)


def _allowed_sources(values: Optional[Iterable[Any]]) -> Optional[set[str]]:
    if values is None:
        return None
    return {str(value) for value in values}
