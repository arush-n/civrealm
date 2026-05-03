"""Training environments: role-filtered minitasks + custom minigames + curriculum."""
from civrealm.civ_team.envs.role_curriculum import (
    ROLE_MINITASKS,
    ROLE_CUSTOM_MINIGAMES,
    CurriculumStage,
    Curriculum,
    default_curriculum,
)
from civrealm.civ_team.envs.custom_minigames import (
    MinigameSpec,
    CustomMinigameEnv,
    MINIGAME_REGISTRY,
    register_minigame,
)

__all__ = [
    "ROLE_MINITASKS",
    "ROLE_CUSTOM_MINIGAMES",
    "CurriculumStage",
    "Curriculum",
    "default_curriculum",
    "RoleMinitaskEnv",
    "make_role_env",
    "CommandedRoleMinitaskEnv",
    "FixedCommandBrain",
    "make_commanded_role_env",
    "ExtractedDecisionSlice",
    "ExtractedFreecivSliceEnv",
    "extract_slices_from_trace_file",
    "make_extracted_env",
    "ArenaAction",
    "ArenaCivState",
    "ArenaScenario",
    "MultiCivArenaEnv",
    "ScriptedArenaCivAgent",
    "make_arena_scenario",
    "ArenaRoleTrainingEnv",
    "ArenaCivTrainingEnv",
    "make_arena_role_training_env",
    "make_arena_civ_training_env",
    "MinigameSpec",
    "CustomMinigameEnv",
    "MINIGAME_REGISTRY",
    "register_minigame",
]


def __getattr__(name):
    if name in {"RoleMinitaskEnv", "make_role_env"}:
        from civrealm.civ_team.envs.role_env import RoleMinitaskEnv, make_role_env
        return {
            "RoleMinitaskEnv": RoleMinitaskEnv,
            "make_role_env": make_role_env,
        }[name]
    if name in {"CommandedRoleMinitaskEnv", "FixedCommandBrain", "make_commanded_role_env"}:
        from civrealm.civ_team.envs import hierarchical_training_env
        return getattr(hierarchical_training_env, name)
    if name in {
        "ExtractedDecisionSlice",
        "ExtractedFreecivSliceEnv",
        "extract_slices_from_trace_file",
        "make_extracted_env",
    }:
        from civrealm.civ_team.envs import extracted_freeciv
        return getattr(extracted_freeciv, name)
    if name in {
        "ArenaAction",
        "ArenaCivState",
        "ArenaScenario",
        "MultiCivArenaEnv",
        "ScriptedArenaCivAgent",
        "make_arena_scenario",
    }:
        from civrealm.civ_team.envs import civ_arena
        return getattr(civ_arena, name)
    if name in {
        "ArenaRoleTrainingEnv",
        "ArenaCivTrainingEnv",
        "make_arena_role_training_env",
        "make_arena_civ_training_env",
    }:
        from civrealm.civ_team.envs import civ_arena_training
        return getattr(civ_arena_training, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
