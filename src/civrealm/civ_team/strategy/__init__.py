"""Strategic helpers for openings, phases, and long-horizon adaptation."""

from civrealm.civ_team.strategy.early_game import (
    DEFAULT_OPENINGS,
    EarlyGameState,
    OpeningEvolutionStore,
    OpeningPlan,
    apply_opening_to_goal,
    current_opening_name,
    early_game_context,
    extract_early_game_state,
    opening_blend_for_goal,
    opening_by_name,
    record_current_opening_outcome,
    select_opening,
)
from civrealm.civ_team.strategy.emergent import (
    DEFAULT_DIRECTIVES,
    StrategyDirective,
    StrategyEvolutionStore,
    apply_directive_to_goal,
    current_strategy_name,
    directive_by_name,
    emergent_strategy_context,
    record_current_strategy_outcome,
    select_strategy_directive,
)
from civrealm.civ_team.strategy.environment_explainer import (
    EnvironmentFrame,
    build_environment_frame,
    explain_environment,
)
from civrealm.civ_team.strategy.decision_context import (
    DecisionContext,
    build_decision_context,
)
from civrealm.civ_team.strategy.goal_grounding import ground_goal_for_gameplay

__all__ = [
    "DEFAULT_DIRECTIVES",
    "DEFAULT_OPENINGS",
    "EarlyGameState",
    "DecisionContext",
    "EnvironmentFrame",
    "OpeningEvolutionStore",
    "OpeningPlan",
    "StrategyDirective",
    "StrategyEvolutionStore",
    "apply_directive_to_goal",
    "apply_opening_to_goal",
    "build_environment_frame",
    "build_decision_context",
    "current_opening_name",
    "current_strategy_name",
    "directive_by_name",
    "early_game_context",
    "emergent_strategy_context",
    "explain_environment",
    "extract_early_game_state",
    "ground_goal_for_gameplay",
    "opening_blend_for_goal",
    "opening_by_name",
    "record_current_opening_outcome",
    "record_current_strategy_outcome",
    "select_opening",
    "select_strategy_directive",
]
