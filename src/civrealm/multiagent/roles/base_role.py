"""Role interface. A role proposes at most one action per env step."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from civrealm.multiagent.blackboard import TeamBlackboard


@dataclass
class RoleContext:
    observation: Any
    info: Dict[str, Any]
    blackboard: TeamBlackboard
    already_planned_actors: set


class BaseRole:
    """Base class for every role on a civ team.

    Subclasses override `propose` to return a list of `Proposal`s (zero or more).
    The arbiter picks the highest-scoring one across all roles.
    """

    # Higher = more important when ties with other roles. The arbiter combines
    # this with the current blackboard goals and per-proposal score.
    base_priority: float = 1.0

    # Restrict which ctrl_types this role cares about. None = all.
    handles_ctrl_types: Optional[List[str]] = None

    name: str = "base"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:  # optional hook
        pass

    def handles(self, ctrl_type: str) -> bool:
        return self.handles_ctrl_types is None or ctrl_type in self.handles_ctrl_types
