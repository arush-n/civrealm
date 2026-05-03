"""Economy: government form / tax. Matches strategist tech weight."""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.interaction import DecisionSource
from civrealm.civ_team.roles.base import (
    BaseRole, RoleContext, action_source_allowed, legal_actions_for,
)


class EconomyRole(BaseRole):
    name = "economy"
    base_priority = 0.7
    handles_ctrl_types = ["gov"]

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        if not action_source_allowed(ctx, DecisionSource.HEURISTIC):
            return []
        avail = (ctx.info.get("available_actions") or {}).get("gov", {})
        proposals: List[Proposal] = []
        prefer_tech = ctx.blackboard.goals.tech_weight >= 0.3
        candidates = (["republic", "democracy"] if prefer_tech
                      else ["monarchy", "despotism"])
        my_player = _my_player(ctx.info, ctx.observation)
        current_gov = _norm(str(my_player.get("government_name", "")))
        current_rates = (
            int(my_player.get("tax", 0)),
            int(my_player.get("luxury", 0)),
            int(my_player.get("science", 0)),
        )
        desired_rates = (40, 0, 60) if prefer_tech else (50, 0, 50)
        for actor_id, actions in avail.items():
            if ("gov", actor_id) in ctx.already_planned_actors:
                continue
            legal = legal_actions_for(ctx, "gov", actor_id, actions)
            if not legal:
                continue
            pick = None
            for want in candidates:
                for a in legal:
                    norm = _norm(a)
                    if want in norm and "change gov" in norm and want != current_gov:
                        pick = a
                        break
                if pick:
                    break
            if pick is None:
                for a in legal:
                    norm = _norm(a)
                    if norm.startswith("set sci lux tax"):
                        rates = _parse_rates(norm)
                        if rates is not None and rates != current_rates and rates == desired_rates:
                            pick = a
                            break
            if pick is None:
                continue
            proposals.append(Proposal(
                role_name=self.name,
                ctrl_type="gov",
                actor_id=actor_id,
                action_name=pick,
                score=0.4,
                reason="gov matches tech weight",
                extra={"source": DecisionSource.HEURISTIC},
            ))
        return proposals


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")


def _my_player(info, observation):
    obs = observation if isinstance(observation, dict) else {}
    players_obs = obs.get("player") or {}
    player_id = (info or {}).get("my_player_id")
    if player_id in players_obs and isinstance(players_obs[player_id], dict):
        return players_obs[player_id]
    if isinstance(player_id, int) and str(player_id) in players_obs:
        candidate = players_obs[str(player_id)]
        if isinstance(candidate, dict):
            return candidate

    llm_info = (info or {}).get("llm_info") or {}
    players = llm_info.get("player") or {}
    if player_id in players and isinstance(players[player_id], dict):
        return players[player_id]
    if isinstance(player_id, int) and str(player_id) in players:
        candidate = players[str(player_id)]
        if isinstance(candidate, dict):
            return candidate
    return {}


def _parse_rates(action_name: str):
    parts = action_name.split()
    ints = [int(part) for part in parts if part.isdigit()]
    if len(ints) < 3:
        return None
    return ints[-3], ints[-2], ints[-1]
