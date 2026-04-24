"""Per-civ multiagent team: LLM strategist + tensor/heuristic role agents.

See docs/advanced_materials/multiagent_team_design.md for the architecture.
"""
from civrealm.multiagent.blackboard import TeamBlackboard, GoalVector
from civrealm.multiagent.civ_team import CivTeam
from civrealm.multiagent.coordinator import Coordinator
from civrealm.multiagent.arbiter import Arbiter, Proposal

__all__ = [
    "TeamBlackboard",
    "GoalVector",
    "CivTeam",
    "Coordinator",
    "Arbiter",
    "Proposal",
]
