"""Role -> minitask mapping + curriculum scheduler.

The CivRealm paper (2024) used minigames for evaluation. Here we use them for
*training*: each role trains primarily on the minitasks it is responsible for
before graduating to the full game.

Extend by adding custom minigames via `civrealm.civ_team.envs.custom_minigames`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# Built-in FreecivMinitaskEnv types (see src/civrealm/envs/freeciv_minitask_env.py).
ROLE_MINITASKS: Dict[str, List[str]] = {
    "governor": [
        "development_build_city",
        "development_citytile_wonder",
    ],
    "engineer": [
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


@dataclass
class PromotionGate:
    """Multi-signal threshold for advancing past a curriculum stage.

    A stage advances when ALL configured signals meet their threshold over
    the eval window. None on a signal means "ignore it for this stage".
    """
    min_mean_reward: Optional[float] = None
    min_success_rate: Optional[float] = None       # fraction with objective_completed=True
    min_survival_rate: Optional[float] = None      # fraction with survived=True
    max_mean_episode_length: Optional[int] = None  # cap to prove efficiency
    min_score_delta: Optional[float] = None        # avg final_score - initial_score
    min_scenario_metric: Optional[float] = None    # stage-specific (cities/kills/techs)

    def evaluates(self) -> List[str]:
        return [k for k, v in self.__dict__.items() if v is not None]

    def passes(self, agg: Dict[str, float]) -> bool:
        """`agg` is the dict from `gate_metrics_from_window()`."""
        if self.min_mean_reward is not None and agg.get("mean_reward", -1e9) < self.min_mean_reward:
            return False
        if self.min_success_rate is not None and agg.get("success_rate", 0.0) < self.min_success_rate:
            return False
        if self.min_survival_rate is not None and agg.get("survival_rate", 0.0) < self.min_survival_rate:
            return False
        if self.max_mean_episode_length is not None and agg.get("mean_steps", 1e9) > self.max_mean_episode_length:
            return False
        if self.min_score_delta is not None and agg.get("score_delta", -1e9) < self.min_score_delta:
            return False
        if self.min_scenario_metric is not None and agg.get("scenario_metric", -1e9) < self.min_scenario_metric:
            return False
        return True


def gate_metrics_from_window(window: List[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate a list of per-episode metric dicts into the signals
    PromotionGate consumes."""
    if not window:
        return {}
    n = len(window)
    def avg(k, default=0.0):
        return sum(float(w.get(k, default)) for w in window) / n
    def frac(k):
        return sum(1.0 for w in window if w.get(k)) / n
    return {
        "mean_reward": avg("mean_reward"),
        "success_rate": frac("objective_completed"),
        "survival_rate": frac("survived"),
        "mean_steps": avg("steps"),
        "score_delta": avg("score_delta"),
        "scenario_metric": avg("scenario_metric"),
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
    # Multi-signal promotion gate. If None, falls back to legacy reward-only
    # threshold via `advance_threshold`.
    gate: Optional[PromotionGate] = None
    advance_threshold: float = 0.6   # legacy reward-only fallback
    eval_window: int = 8
    # Optional: which scenario-specific signal counts as `scenario_metric`.
    # Examples: "final_cities", "enemy_units_killed", "tech_progress".
    scenario_metric_field: Optional[str] = None

    def is_advanced(self, window: List[Dict[str, float]]) -> bool:
        if not window or len(window) < self.eval_window:
            return False
        agg = gate_metrics_from_window(window)
        if self.gate is not None:
            return self.gate.passes(agg)
        return agg.get("mean_reward", -1e9) >= self.advance_threshold


@dataclass
class Curriculum:
    stages: List[CurriculumStage] = field(default_factory=list)

    def next_stage(self, completed_idx: int) -> Optional[CurriculumStage]:
        nxt = completed_idx + 1
        return self.stages[nxt] if 0 <= nxt < len(self.stages) else None

    def stage_for(self, idx: int) -> CurriculumStage:
        return self.stages[idx]


# Role -> custom minigames (from MINIGAME_REGISTRY).
ROLE_CUSTOM_MINIGAMES: Dict[str, List[str]] = {
    "military":  ["coalition_defense_v1"],
    "governor":  ["economy_boom_v1"],
    "engineer":  ["naval_expansion_v1"],
    "diplomat":  ["diplomacy_trade_v1"],
    "science":   ["tech_race_v1"],
    "team":      ["full_team_50t_v1"],
}


# Per-role default scenario_metric and gate signals.
_ROLE_GATE_DEFAULTS = {
    "governor": dict(scenario_metric_field="final_cities",
                      easy=PromotionGate(min_mean_reward=0.3, min_survival_rate=0.7),
                      normal=PromotionGate(min_mean_reward=0.5, min_success_rate=0.4,
                                            min_survival_rate=0.8),
                      hard=PromotionGate(min_mean_reward=0.6, min_success_rate=0.5,
                                          min_survival_rate=0.85,
                                          min_scenario_metric=3.0)),
    "engineer": dict(scenario_metric_field="final_cities",
                      easy=PromotionGate(min_mean_reward=0.25),
                      normal=PromotionGate(min_mean_reward=0.45,
                                            min_scenario_metric=2.0),
                      hard=PromotionGate(min_mean_reward=0.55,
                                          min_scenario_metric=3.0)),
    "military": dict(scenario_metric_field="enemy_units_killed",
                      easy=PromotionGate(min_mean_reward=0.3, min_survival_rate=0.6),
                      normal=PromotionGate(min_mean_reward=0.5, min_survival_rate=0.7,
                                            min_scenario_metric=3.0),
                      hard=PromotionGate(min_mean_reward=0.6, min_survival_rate=0.8,
                                          min_scenario_metric=6.0)),
    "diplomat": dict(scenario_metric_field="success_rate",
                      easy=PromotionGate(min_success_rate=0.3),
                      normal=PromotionGate(min_success_rate=0.5),
                      hard=PromotionGate(min_success_rate=0.7)),
    "science":  dict(scenario_metric_field="tech_progress",
                      easy=PromotionGate(min_scenario_metric=1.0),
                      normal=PromotionGate(min_scenario_metric=2.0),
                      hard=PromotionGate(min_scenario_metric=3.0)),
    "naval":    dict(scenario_metric_field="enemy_units_killed",
                      easy=PromotionGate(min_mean_reward=0.3),
                      normal=PromotionGate(min_mean_reward=0.5),
                      hard=PromotionGate(min_mean_reward=0.6)),
}


def default_curriculum(role: str) -> Curriculum:
    """Staged progression with multi-signal promotion gates."""
    base = ROLE_MINITASKS.get(role, [])
    custom = ROLE_CUSTOM_MINIGAMES.get(role, [])
    gates = _ROLE_GATE_DEFAULTS.get(role, {})
    sm_field = gates.get("scenario_metric_field")
    stages: List[CurriculumStage] = []
    if base:
        stages.append(CurriculumStage(
            name=f"{role}_easy", role=role, minitasks=base,
            episodes=16, max_steps=512, level="easy",
            gate=gates.get("easy"), scenario_metric_field=sm_field,
            advance_threshold=0.3))
        stages.append(CurriculumStage(
            name=f"{role}_normal", role=role, minitasks=base,
            episodes=24, max_steps=1024, level="normal",
            gate=gates.get("normal"), scenario_metric_field=sm_field,
            advance_threshold=0.5))
    if custom:
        stages.append(CurriculumStage(
            name=f"{role}_custom_drill", role=role,
            minitasks=[], custom=custom,
            episodes=24, max_steps=1500, level="normal",
            gate=gates.get("normal"), scenario_metric_field=sm_field,
            advance_threshold=0.5))
    if base:
        stages.append(CurriculumStage(
            name=f"{role}_hard", role=role, minitasks=base,
            episodes=32, max_steps=2048, level="hard",
            gate=gates.get("hard"), scenario_metric_field=sm_field,
            advance_threshold=0.6))
    stages.append(CurriculumStage(
        name=f"{role}_full_game", role=role,
        minitasks=ROLE_MINITASKS["team"], episodes=16, max_steps=4096,
        level="normal", scenario_metric_field=sm_field,
        advance_threshold=0.0))
    return Curriculum(stages=stages)
