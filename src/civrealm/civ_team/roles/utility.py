"""Catch-all role: guarantees every unplanned actor gets a legal proposal.

Runs last with low priority. Covers unit types not matched by military/
engineer (diplomat units, spies, missionaries, boats without keywords),
and any ctrl_type a specialist missed (e.g. 'tech' if ScienceRole bailed).
"""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.interaction import DecisionSource
from civrealm.civ_team.roles.base import (
    BaseRole, RoleContext, action_source_allowed, legal_actions_for,
)


SKIP_ACTIONS = ("keep activity", "keep_activity")
PREFERRED_PREFIXES = ("goto", "move", "sentry", "fortify", "auto", "wait")
SKIP_CTRL_TYPES = {"player", "gov", "dipl"}


class UtilityRole(BaseRole):
    """Fires on any ctrl_type that still has legal actors at proposal time."""
    name = "utility"
    base_priority = 0.2

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        if not action_source_allowed(ctx, DecisionSource.UTILITY):
            return []
        avail = ctx.info.get("available_actions") or {}
        proposals: List[Proposal] = []
        for ctrl_type, actors in avail.items():
            if ctrl_type in SKIP_CTRL_TYPES:
                continue
            for actor_id, actions in (actors or {}).items():
                if (ctrl_type, actor_id) in ctx.already_planned_actors:
                    continue
                legal = legal_actions_for(ctx, ctrl_type, actor_id, actions)
                if not legal:
                    continue
                pick = self._pick(legal)
                if pick is None:
                    continue
                proposals.append(Proposal(
                    role_name=self.name,
                    ctrl_type=ctrl_type,
                    actor_id=actor_id,
                    action_name=pick,
                    score=0.15,
                    reason=f"utility fallback {ctrl_type}",
                    extra={"source": DecisionSource.UTILITY},
                ))
        return proposals

    @staticmethod
    def _pick(legal: List[str]):
        filtered = [a for a in legal if _norm(a) not in SKIP_ACTIONS]
        pool = filtered or legal
        for pref in PREFERRED_PREFIXES:
            for a in pool:
                if _norm(a).startswith(pref):
                    return a
        return pool[0]


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")
