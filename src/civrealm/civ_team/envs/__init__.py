"""Training environments: role-filtered minitasks + custom minigames + curriculum."""
from civrealm.civ_team.envs.role_curriculum import (
    ROLE_MINITASKS,
    ROLE_CUSTOM_MINIGAMES,
    CurriculumStage,
    Curriculum,
    default_curriculum,
)
from civrealm.civ_team.envs.role_env import RoleMinitaskEnv, make_role_env
from civrealm.civ_team.envs.custom_minigames import (
    MinigameSpec,
    CustomMinigameEnv,
    MINIGAME_REGISTRY,
    register_minigame,
    list_minigames,
)

__all__ = [
    "ROLE_MINITASKS",
    "ROLE_CUSTOM_MINIGAMES",
    "CurriculumStage",
    "Curriculum",
    "default_curriculum",
    "RoleMinitaskEnv",
    "make_role_env",
    "MinigameSpec",
    "CustomMinigameEnv",
    "MINIGAME_REGISTRY",
    "register_minigame",
    "list_minigames",
]
