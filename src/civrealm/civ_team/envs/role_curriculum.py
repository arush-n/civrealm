"""Role -> minitask mapping + curriculum scheduler.

The CivRealm paper (2024) used minigames for evaluation. Here we use them for
*training*: each role trains primarily on the minitasks it is responsible for
before graduating to the full game.

Extend by adding custom minigames via `civrealm.civ_team.envs.custom_minigames`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


# Built-in FreecivMinitaskEnv types (see src/civrealm/envs/freeciv_minitask_env.py).
ROLE_MINITASKS: Dict[str, List[str]] = {
    "governor": [
        "development_citytile_wonder",
    ],
    "engineer": [
        "development_build_city",
        "development_build_infra",
        "development_transport",
    ],
    "military": [
        "battle_ancient_era",
        "battle_medieval",
        "battle_modern_era",
        "battle_industry_era",
        "battle_info_era",
        "battle_attack_city",
        "battle_defend_city",
    ],
    "naval": [
        "battle_naval",
        "battle_naval_modern",
    ],
    "team": [
        "fullgame_50_turn_objectives",
    ],
}


ROLE_CUSTOM_MINIGAMES: Dict[str, List[str]] = {
    # Governor PPO needs city-production decision surfaces. The current
    # expansion/science custom minigames expose mostly engineer/science
    # surfaces, so keep governor on its built-in city minitask until a
    # governor-specific production drill exists.
    "governor": [],
    "engineer": [
        "settle_3_cities_30t_v1",
    ],
    "military": [
        "survive_two_civ_attack_40t_v1",
    ],
    "science": [
        "currency_by_turn_40_v1",
    ],
    "team": [
        "settle_3_cities_30t_v1",
        "survive_two_civ_attack_40t_v1",
        "currency_by_turn_40_v1",
    ],
}


@dataclass
class CurriculumStage:
    """One stage of training. `minitasks` may mix built-in names and custom ids."""
    name: str
    role: str
    minitasks: List[str]
    episodes: int = 16
    max_steps: int = 1024
    # Difficulty escalation: "easy" | "normal" | "hard".
    level: str = "easy"
    # Optional: custom-minigame ids (from MINIGAME_REGISTRY). None = use minitasks only.
    custom: List[str] = field(default_factory=list)
    # Advance to the next stage once mean reward over last `eval_window` beats this.
    advance_threshold: float = 0.6
    eval_window: int = 8


@dataclass
class Curriculum:
    stages: List[CurriculumStage] = field(default_factory=list)

    def next_stage(self, completed_idx: int) -> Optional[CurriculumStage]:
        nxt = completed_idx + 1
        return self.stages[nxt] if 0 <= nxt < len(self.stages) else None

    def stage_for(self, idx: int) -> CurriculumStage:
        return self.stages[idx]


def default_curriculum(role: str) -> Curriculum:
    """A reasonable staged progression for one role.

    The pattern is: easy built-in minitasks -> normal -> hard -> full game.
    Custom minigames can be inserted between stages for targeted skill drills.
    """
    base = ROLE_MINITASKS.get(role, [])
    custom = ROLE_CUSTOM_MINIGAMES.get(role, [])
    stages: List[CurriculumStage] = []
    if base:
        stages.append(CurriculumStage(
            name=f"{role}_easy", role=role, minitasks=base,
            episodes=16, max_steps=512, level="easy",
            custom=custom, advance_threshold=0.3))
        stages.append(CurriculumStage(
            name=f"{role}_normal", role=role, minitasks=base,
            episodes=24, max_steps=1024, level="normal", advance_threshold=0.5))
        stages.append(CurriculumStage(
            name=f"{role}_hard", role=role, minitasks=base,
            episodes=32, max_steps=2048, level="hard", advance_threshold=0.6))
    stages.append(CurriculumStage(
        name=f"{role}_full_game", role=role,
        minitasks=ROLE_MINITASKS["team"], episodes=16, max_steps=4096,
        level="normal", custom=ROLE_CUSTOM_MINIGAMES["team"],
        advance_threshold=0.0))
    return Curriculum(stages=stages)
