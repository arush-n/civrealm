"""Role implementations and non-acting advisor subagents for CivTeam."""

from civrealm.civ_team.roles.base import BaseRole, RoleContext
from civrealm.civ_team.roles.strategist import StrategistRole
from civrealm.civ_team.roles.diplomat import DiplomatRole
from civrealm.civ_team.roles.military import MilitaryRole
from civrealm.civ_team.roles.engineer import EngineerRole
from civrealm.civ_team.roles.governor import GovernorRole
from civrealm.civ_team.roles.science import ScienceRole
from civrealm.civ_team.roles.economy import EconomyRole
from civrealm.civ_team.roles.utility import UtilityRole
from civrealm.civ_team.roles.advisors import (
    ThreatMapAdvisor,
    CityPlanAdvisor,
    InteractionBudgetAdvisor,
    SettlementAdvisor,
    MechanicsTutorAdvisor,
    PublicMoodAdvisor,
    AmbitionBrokerAdvisor,
    SuccessionCouncilAdvisor,
    StrategyTutorAdvisor,
    DefenseAdvisor,
    DiplomacyReviewAdvisor,
    CartographerLogisticsAdvisor,
    CityHealthMonitorAdvisor,
    TerritoryManagerAdvisor,
    IntelligenceDirectorAdvisor,
    VerificationAuditorAdvisor,
    MCTSRolloutPlannerAdvisor,
    WarGamesCouncilAdvisor,
    HistorianArchivistAdvisor,
    TrainingDirectorAdvisor,
    ResearchAdvisor,
    EconomyPlanningAdvisor,
    call_advisor_subagent,
)

__all__ = [
    "BaseRole", "RoleContext",
    "StrategistRole", "DiplomatRole", "MilitaryRole", "EngineerRole",
    "GovernorRole", "ScienceRole", "EconomyRole", "UtilityRole",
    "ThreatMapAdvisor", "CityPlanAdvisor", "InteractionBudgetAdvisor",
    "SettlementAdvisor", "MechanicsTutorAdvisor",
    "PublicMoodAdvisor", "AmbitionBrokerAdvisor",
    "SuccessionCouncilAdvisor", "StrategyTutorAdvisor", "DefenseAdvisor",
    "DiplomacyReviewAdvisor", "CartographerLogisticsAdvisor",
    "CityHealthMonitorAdvisor", "TerritoryManagerAdvisor",
    "IntelligenceDirectorAdvisor", "VerificationAuditorAdvisor",
    "MCTSRolloutPlannerAdvisor", "WarGamesCouncilAdvisor", "HistorianArchivistAdvisor",
    "TrainingDirectorAdvisor", "ResearchAdvisor",
    "EconomyPlanningAdvisor", "call_advisor_subagent",
]
