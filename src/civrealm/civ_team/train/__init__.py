"""Training: curriculum-driven PPO, replay, league self-play."""
from civrealm.civ_team.train.ppo import PPOConfig, PPOTrainer, Trajectory
from civrealm.civ_team.train.curriculum_runner import run_curriculum
from civrealm.civ_team.train.league import LeagueConfig, run_league
from civrealm.civ_team.train.minigame_trainer import (
    train_on_minigame, MinigameReport,
)
from civrealm.civ_team.train.arbiter_trainer import train as train_arbiter_offline

__all__ = [
    "PPOConfig", "PPOTrainer", "Trajectory",
    "run_curriculum",
    "LeagueConfig", "run_league",
    "train_on_minigame", "MinigameReport",
    "train_arbiter_offline",
]
