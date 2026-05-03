"""Reinforcement-learning namespace for tensor policy improvement.

Current PPO code remains in `civrealm.civ_team.train.ppo` and arena training
remains in `civrealm.civ_team.train.arena_executor` for CLI compatibility.
"""

from civrealm.civ_team.train.ppo import PPOConfig, PPOTrainer, Trajectory

__all__ = ["PPOConfig", "PPOTrainer", "Trajectory"]
