"""Training: curriculum-driven PPO, replay, league self-play."""
from civrealm.civ_team.train.ppo import PPOConfig, PPOTrainer, Trajectory
from civrealm.civ_team.train.curriculum_runner import run_curriculum
from civrealm.civ_team.train.league import LeagueConfig, run_league

__all__ = [
    "PPOConfig", "PPOTrainer", "Trajectory",
    "run_curriculum",
    "LeagueConfig", "run_league",
]
