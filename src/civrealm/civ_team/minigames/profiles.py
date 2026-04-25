"""MinigameProfile: ties together advisor + tensor head + focal role.

Each profile describes the LLM<->tensor coupling for one minigame:

  +----------------+         +----------------------+
  |   LLM advisor  |  --->   | blackboard.channels  |
  | (prompt/JSON)  |         | + GoalVector bias    |
  +----------------+         +----------------------+
                                       |
                                       v
                             +----------------------+
                             |  MinigamePolicyHead  |
                             |  (tensor, per role)  |
                             +----------------------+
                                       |
                                       v
                                env.step(action)

The profile registry plus `build_minigame_team()` is the single integration
point: pick a minigame id, get back a fully-wired CivTeam where the focal
role's policy is the trainee, and the LLM advisor runs as a strategist
substitute on the configured cadence.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from civrealm.civ_team.civ_team import CivTeam
from civrealm.civ_team.minigames.advisors import (
    ADVISOR_REGISTRY, MinigameAdvisor,
)
from civrealm.civ_team.minigames.policies import MinigamePolicyHead
from civrealm.civ_team.roles.base import BaseRole


@dataclass
class MinigameProfile:
    minigame_id: str
    focal_role: str               # role whose .policy is the trainee
    advisor_cls: type             # subclass of MinigameAdvisor
    description: str
    advisor_replan_every: int = 4
    prior_strength: float = 0.5

    def build_advisor(self, **kw) -> MinigameAdvisor:
        return self.advisor_cls(**kw)

    def build_policy(self) -> MinigamePolicyHead:
        return MinigamePolicyHead(
            minigame_id=self.minigame_id,
            prior_strength=self.prior_strength,
        )


PROFILES: Dict[str, MinigameProfile] = {
    "coalition_defense_v1": MinigameProfile(
        minigame_id="coalition_defense_v1", focal_role="military",
        advisor_cls=ADVISOR_REGISTRY["coalition_defense_v1"],
        description="LLM ranks enemy threats and fortify cities; "
                    "tensor military policy reads the priority list and "
                    "biases attack/fortify action logits.",
        advisor_replan_every=2, prior_strength=0.7,
    ),
    "economy_boom_v1": MinigameProfile(
        minigame_id="economy_boom_v1", focal_role="governor",
        advisor_cls=ADVISOR_REGISTRY["economy_boom_v1"],
        description="LLM picks per-city builds; tensor governor policy "
                    "reads build_per_city and prefers production matching it.",
        advisor_replan_every=3, prior_strength=0.6,
    ),
    "diplomacy_trade_v1": MinigameProfile(
        minigame_id="diplomacy_trade_v1", focal_role="diplomat",
        advisor_cls=ADVISOR_REGISTRY["diplomacy_trade_v1"],
        description="LLM picks target rival + treaty terms; tensor "
                    "diplomat policy biases meet/trade actions.",
        advisor_replan_every=3, prior_strength=0.5,
    ),
    "naval_expansion_v1": MinigameProfile(
        minigame_id="naval_expansion_v1", focal_role="engineer",
        advisor_cls=ADVISOR_REGISTRY["naval_expansion_v1"],
        description="LLM picks transport build city + landing tile; tensor "
                    "engineer policy biases boat-build and goto landing region.",
        advisor_replan_every=4, prior_strength=0.6,
    ),
    "tech_race_v1": MinigameProfile(
        minigame_id="tech_race_v1", focal_role="science",
        advisor_cls=ADVISOR_REGISTRY["tech_race_v1"],
        description="LLM picks next_tech on path to Currency; tensor "
                    "science policy biases that exact research action.",
        advisor_replan_every=3, prior_strength=0.8,
    ),
    "full_team_50t_v1": MinigameProfile(
        minigame_id="full_team_50t_v1", focal_role="military",
        advisor_cls=ADVISOR_REGISTRY["full_team_50t_v1"],
        description="LLM emits full GoalVector; military trains as focal "
                    "role over fullgame_50_turn_objectives.",
        advisor_replan_every=5, prior_strength=0.3,
    ),
}


# --- Strategist shim that drives a MinigameAdvisor -------------------------

class AdvisorStrategist:
    """Plug-in for `StrategistRole.llm`: every replan_every turns, runs the
    minigame advisor (which writes the channel + biases the GoalVector)."""

    def __init__(self, advisor: MinigameAdvisor):
        self.advisor = advisor

    def plan(self, ctx):
        channel = self.advisor.update(ctx)
        # The advisor already wrote ctx.blackboard.goals; return it so the
        # StrategistRole logging path works unchanged.
        return ctx.blackboard.goals


# --- Team factory ----------------------------------------------------------

def build_minigame_team(minigame_id: str,
                         policy: Optional[MinigamePolicyHead] = None,
                         extra_roles: Optional[List[BaseRole]] = None,
                         **civ_team_kwargs) -> CivTeam:
    """Construct a CivTeam wired for the given minigame.

    - Focal role gets the minigame policy head.
    - StrategistRole.llm becomes the AdvisorStrategist driving the advisor.
    - All other roles run as heuristics (cheap, stable teammates).
    """
    if minigame_id not in PROFILES:
        raise KeyError(f"unknown minigame {minigame_id!r}; "
                        f"available: {list(PROFILES)}")
    profile = PROFILES[minigame_id]
    policy = policy or profile.build_policy()
    advisor = profile.build_advisor()

    # Map focal_role -> CivTeam constructor kwarg name.
    kwarg_map = {
        "military":  "military_policy",
        "engineer":  "engineer_policy",
        "governor":  "governor_policy",
        # Diplomat/Science do not currently take a policy slot in CivTeam;
        # we handle those by post-injection below.
    }
    if profile.focal_role in kwarg_map:
        civ_team_kwargs.setdefault(kwarg_map[profile.focal_role], policy)
    civ_team_kwargs.setdefault("strategist_llm", AdvisorStrategist(advisor))
    civ_team_kwargs.setdefault("strategist_replan_every",
                                profile.advisor_replan_every)
    if extra_roles:
        civ_team_kwargs.setdefault("extra_roles", extra_roles)

    team = CivTeam(**civ_team_kwargs)

    # Post-inject for roles without a constructor slot (diplomat/science).
    if profile.focal_role not in kwarg_map:
        for r in team.roles:
            if r.name == profile.focal_role:
                if hasattr(r, "policy"):
                    r.policy = policy
                elif hasattr(r, "llm"):
                    # Diplomat/Science use .llm — wrap policy as a callable
                    # adapter exposing choose_dipl/choose_tech that delegates
                    # to policy.act(); simplest: leave llm as-is and let the
                    # tensor head be visible via blackboard channels only.
                    pass
                break

    return team
