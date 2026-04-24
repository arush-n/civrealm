"""Coordinator: routes the current env state through every role to collect proposals."""
from typing import Any, Dict, List

from civrealm.multiagent.arbiter import Proposal
from civrealm.multiagent.blackboard import TeamBlackboard
from civrealm.multiagent.roles.base_role import BaseRole, RoleContext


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
                out = role.propose(ctx)
            except Exception as exc:  # one broken role must not kill the turn
                blackboard.log_event(f"role {role.name} errored: {exc!r}")
                continue
            for p in out:
                if p is None:
                    continue
                ctx.already_planned_actors.add((p.ctrl_type, p.actor_id))
                proposals.append(p)
        return proposals
