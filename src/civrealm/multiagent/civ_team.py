"""Per-civ team: glues Strategist + tactical roles + Coordinator + Arbiter.

Plugs into the CivRealm env as a drop-in replacement for a single BaseAgent.
"""
from typing import Any, Dict, List, Optional, Tuple

from civrealm.agents.base_agent import BaseAgent
from civrealm.freeciv.utils.freeciv_logging import fc_logger

from civrealm.multiagent.arbiter import Arbiter
from civrealm.multiagent.blackboard import TeamBlackboard
from civrealm.multiagent.coordinator import Coordinator
from civrealm.multiagent.roles import (
    StrategistRole, DiplomatRole, MilitaryRole, EngineerRole,
    GovernorRole, ScienceRole, EconomyRole,
)
from civrealm.multiagent.roles.base_role import BaseRole


class CivTeam(BaseAgent):
    """A full team of role agents playing one civilization.

    Usage mirrors any other CivRealm agent::

        team = CivTeam()
        obs, info = env.reset()
        while not done:
            action = team.act(obs, info)
            obs, reward, done, trunc, info = env.step(action)
    """

    def __init__(self,
                 strategist_llm=None,
                 diplomat_llm=None,
                 military_policy=None,
                 engineer_policy=None,
                 governor_policy=None,
                 strategist_replan_every: int = 5,
                 civ_id: Optional[int] = None,
                 extra_roles: Optional[List[BaseRole]] = None):
        super().__init__()
        self.blackboard = TeamBlackboard(civ_id=civ_id)
        self.strategist = StrategistRole(
            llm_client=strategist_llm, replan_every=strategist_replan_every)
        self.roles: List[BaseRole] = [
            self.strategist,
            DiplomatRole(llm_client=diplomat_llm),
            MilitaryRole(tensor_policy=military_policy),
            EngineerRole(tensor_policy=engineer_policy),
            GovernorRole(tensor_policy=governor_policy),
            ScienceRole(),
            EconomyRole(),
        ]
        if extra_roles:
            self.roles.extend(extra_roles)
        self.coordinator = Coordinator(self.roles)
        self.arbiter = Arbiter()

    # --- BaseAgent interface ------------------------------------------------
    def act(self, observation: Any, info: Dict[str, Any]
            ) -> Optional[Tuple[str, int, str]]:
        self.blackboard.turn = info.get("turn", self.blackboard.turn)

        proposals = self.coordinator.gather(observation, info, self.blackboard)
        if not proposals:
            fc_logger.debug("CivTeam: no role proposed an action this step")
            return None

        choice = self.arbiter.pick(proposals, self.blackboard)
        if choice is None:
            return None

        self.blackboard.log_event(
            f"T{self.blackboard.turn} {choice.role_name} -> "
            f"{choice.ctrl_type}:{choice.actor_id}:{choice.action_name} "
            f"({choice.reason})"
        )
        return (choice.ctrl_type, choice.actor_id, choice.action_name)

    # --- inspection ---------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        """Return a summary of the team's internal state (for logs / UI)."""
        g = self.blackboard.goals
        return {
            "turn": self.blackboard.turn,
            "goals": {
                "expansion": g.expansion_weight,
                "military": g.military_weight,
                "tech": g.tech_weight,
                "diplomacy": g.diplomacy_weight,
                "notes": g.notes,
                "tech_focus": g.tech_focus,
                "build_focus": g.build_focus,
            },
            "last_strategist_turn": self.blackboard.last_strategist_turn,
            "events": list(self.blackboard.recent_events[-8:]),
        }
