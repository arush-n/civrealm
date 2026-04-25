"""Minigame profiles: per-minigame LLM advisor + tensor policy head + team factory."""
from civrealm.civ_team.minigames.advisors import (
    MinigameAdvisor, ADVISOR_REGISTRY,
    CoalitionDefenseAdvisor, EconomyBoomAdvisor, DiplomacyTradeAdvisor,
    NavalExpansionAdvisor, TechRaceAdvisor, FullTeamAdvisor,
)
from civrealm.civ_team.minigames.policies import (
    MinigamePolicyHead, CHANNEL_FEATURIZERS, CHANNEL_PRIORS, CHANNEL_FEAT_DIM,
)
from civrealm.civ_team.minigames.profiles import (
    MinigameProfile, PROFILES, AdvisorStrategist, build_minigame_team,
)

__all__ = [
    "MinigameAdvisor", "ADVISOR_REGISTRY",
    "CoalitionDefenseAdvisor", "EconomyBoomAdvisor", "DiplomacyTradeAdvisor",
    "NavalExpansionAdvisor", "TechRaceAdvisor", "FullTeamAdvisor",
    "MinigamePolicyHead", "CHANNEL_FEATURIZERS", "CHANNEL_PRIORS",
    "CHANNEL_FEAT_DIM",
    "MinigameProfile", "PROFILES", "AdvisorStrategist", "build_minigame_team",
]
