"""Imitation-learning entry points for tensor executor warm starts.

The active implementation currently lives in
`civrealm.civ_team.train.behavior_clone_executor` so existing CLIs remain stable.
This namespace documents the boundary for future imitation-specific modules.
"""

from civrealm.civ_team.train.behavior_clone_executor import (
    BehaviorCloneConfig,
    build_behavior_clone_examples,
    train_behavior_clone_executor,
)

__all__ = [
    "BehaviorCloneConfig",
    "build_behavior_clone_examples",
    "train_behavior_clone_executor",
]
