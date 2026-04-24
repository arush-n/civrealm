"""Coordinator: collects proposals from every role."""
from typing import Any, Dict, List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.roles.base import BaseRole, RoleContext


class Coordinator:
    def __init__(self, roles: List[BaseRole]):
        self.roles = roles

    def gather(self, observation: Any, info: Dict[str, Any],
               blackboard: TeamBlackboard) -> List[Proposal]:
        ctx = RoleContext(
            observation=observation,
            info=info,
            blackboard=blackboard,
            already_planned_actors=set(),
        )
        proposals: List[Proposal] = []
        for role in self.roles:
            try:
                out = role.propose(ctx) or []
            except Exception as exc:
                blackboard.log_event(f"role {role.name} errored: {exc!r}")
                continue
            for p in out:
                if p is None:
                    continue
                ctx.already_planned_actors.add((p.ctrl_type, p.actor_id))
                proposals.append(p)
        return proposals
