"""CivTeam: env-facing BaseAgent that wraps the whole role team."""
from typing import Any, Dict, List, Optional, Tuple

from civrealm.agents.base_agent import BaseAgent
from civrealm.freeciv.utils.freeciv_logging import fc_logger

from civrealm.civ_team.arbiter import Arbiter
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.coordinator import Coordinator
from civrealm.civ_team.roles import (
    BaseRole, StrategistRole, DiplomatRole, MilitaryRole,
    EngineerRole, GovernorRole, ScienceRole, EconomyRole, UtilityRole,
)


class CivTeam(BaseAgent):
    """Drop-in BaseAgent controlling one civ with a full role team."""

    def __init__(self,
                 strategist_llm=None,
                 diplomat_llm=None,
                 science_llm=None,
                 military_policy=None,
                 engineer_policy=None,
                 governor_policy=None,
                 arbiter: Optional[Arbiter] = None,
                 critic=None,
                 critic_gap_threshold: float = 0.25,
                 strategist_replan_every: int = 5,
                 civ_id: Optional[int] = None,
                 extra_roles: Optional[List[BaseRole]] = None):
        super().__init__()
        self.blackboard = TeamBlackboard(civ_id=civ_id)
        self.strategist = StrategistRole(
            llm=strategist_llm, replan_every=strategist_replan_every)
        # Specialists first (higher priority); utility last catches leftovers.
        self.roles: List[BaseRole] = [
            self.strategist,
            DiplomatRole(llm=diplomat_llm),
            MilitaryRole(policy=military_policy),
            EngineerRole(policy=engineer_policy),
            GovernorRole(policy=governor_policy),
            ScienceRole(llm=science_llm),
            EconomyRole(),
        ]
        if extra_roles:
            self.roles.extend(extra_roles)
        self.roles.append(UtilityRole())
        self.coordinator = Coordinator(self.roles)
        self.arbiter = arbiter if arbiter is not None else Arbiter()
        self.critic = critic
        self.critic_gap_threshold = critic_gap_threshold

    def act(self, observation: Any, info: Dict[str, Any]
            ) -> Optional[Tuple[str, int, str]]:
        self.blackboard.turn = info.get("turn", self.blackboard.turn)
        if not (info or {}).get("available_actions"):
            return None
        proposals = self.coordinator.gather(observation, info, self.blackboard)
        if not proposals:
            fc_logger.debug("CivTeam: no proposal this step")
            return None
        self._maybe_apply_critic(proposals)
        choice = self.arbiter.pick(proposals, self.blackboard)
        if choice is None:
            return None
        # Candidate logging for learned arbiters that support it.
        log_fn = getattr(self.arbiter, "log_step", None)
        if callable(log_fn):
            try:
                chosen_idx = proposals.index(choice)
                log_fn(proposals, chosen_idx, self.blackboard, info, observation)
            except Exception as exc:
                self.blackboard.log_event(f"arbiter log_step failed: {exc!r}")
        self.blackboard.bump(f"role_action.{choice.role_name}")
        self.blackboard.log_event(
            f"T{self.blackboard.turn} {choice.role_name} -> "
            f"{choice.ctrl_type}:{choice.actor_id}:{choice.action_name}"
        )
        return (choice.ctrl_type, choice.actor_id, choice.action_name)

    def _maybe_apply_critic(self, proposals) -> None:
        """Only invoke the LLM critic on tight calls — otherwise skip."""
        if self.critic is None or len(proposals) < 2:
            return
        prios = sorted(
            (self.arbiter.priority(p, self.blackboard) for p in proposals),
            reverse=True,
        )
        if prios[0] - prios[1] >= self.critic_gap_threshold:
            return
        try:
            adj = self.critic.adjust(proposals) or {}
        except Exception as exc:
            self.blackboard.log_event(f"critic failed: {exc!r}")
            return
        for p in proposals:
            if p.role_name in adj:
                p.score += float(adj[p.role_name])

    def snapshot(self) -> Dict[str, Any]:
        return {
            "turn": self.blackboard.turn,
            "goals": self.blackboard.goals.as_dict(),
            "last_strategist_turn": self.blackboard.last_strategist_turn,
            "events": list(self.blackboard.recent_events[-10:]),
            "metrics": dict(self.blackboard.metrics),
        }
