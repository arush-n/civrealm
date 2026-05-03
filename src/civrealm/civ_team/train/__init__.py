"""Training utilities with lazy imports.

Keep package import offline-safe: trace/replay helpers should not import the
Freeciv env stack just because `civrealm.civ_team.train` was imported.
"""

__all__ = [
    "PPOConfig",
    "PPOTrainer",
    "Trajectory",
    "CentralizedTeamCritic",
    "JointRoleTrainConfig",
    "JointRoleTrainer",
    "attach_policies_to_team",
    "make_joint_team_factory",
    "collect_joint_role_rollout",
    "evaluate_joint_probe_gate",
    "JointLiveProbeConfig",
    "run_joint_live_probe",
    "JointTinyTrainConfig",
    "run_joint_tiny_training",
    "ctde_probe_enabled",
    "load_ctde_probe_policies",
    "run_curriculum",
    "LeagueConfig",
    "run_league",
    "TracePolicyDataset",
    "BrainCommand",
    "CommandedActionExample",
    "HierarchicalDistillConfig",
    "train_executor_prior",
    "ArenaExecutorTrainConfig",
    "TabularArenaExecutorPolicy",
    "train_arena_executor",
    "ArenaPreferencePrior",
    "build_arena_preference_prior",
    "ArenaTrainingProgramConfig",
    "ArenaProgramPlan",
    "run_arena_training_program",
    "BehaviorCloneConfig",
    "build_behavior_clone_examples",
    "train_behavior_clone_executor",
]


def __getattr__(name):
    if name in {"PPOConfig", "PPOTrainer", "Trajectory"}:
        from civrealm.civ_team.train import ppo
        return getattr(ppo, name)
    if name == "CentralizedTeamCritic":
        from civrealm.civ_team.train.ctde import CentralizedTeamCritic
        return CentralizedTeamCritic
    if name in {"JointRoleTrainConfig", "JointRoleTrainer"}:
        from civrealm.civ_team.train import joint_training
        return getattr(joint_training, name)
    if name in {
        "attach_policies_to_team",
        "make_joint_team_factory",
        "collect_joint_role_rollout",
    }:
        from civrealm.civ_team.train import joint_rollout
        return getattr(joint_rollout, name)
    if name in {"JointLiveProbeConfig", "run_joint_live_probe"}:
        from civrealm.civ_team.train import joint_live_probe
        return getattr(joint_live_probe, name)
    if name in {"JointTinyTrainConfig", "run_joint_tiny_training"}:
        from civrealm.civ_team.train import joint_tiny_train
        return getattr(joint_tiny_train, name)
    if name in {"ctde_probe_enabled", "load_ctde_probe_policies"}:
        from civrealm.civ_team.train import joint_checkpoint
        return getattr(joint_checkpoint, name)
    if name == "evaluate_joint_probe_gate":
        from civrealm.civ_team.train.joint_gate import evaluate_joint_probe_gate
        return evaluate_joint_probe_gate
    if name == "run_curriculum":
        from civrealm.civ_team.train.curriculum_runner import run_curriculum
        return run_curriculum
    if name in {"LeagueConfig", "run_league"}:
        from civrealm.civ_team.train import league
        return getattr(league, name)
    if name == "TracePolicyDataset":
        from civrealm.civ_team.train.trace_dataset import TracePolicyDataset
        return TracePolicyDataset
    if name in {"BrainCommand", "CommandedActionExample"}:
        from civrealm.civ_team.train import hierarchy
        return getattr(hierarchy, name)
    if name in {"HierarchicalDistillConfig", "train_executor_prior"}:
        from civrealm.civ_team.train import hierarchical_distill
        return getattr(hierarchical_distill, name)
    if name in {
        "ArenaExecutorTrainConfig",
        "TabularArenaExecutorPolicy",
        "train_arena_executor",
    }:
        from civrealm.civ_team.train import arena_executor
        return getattr(arena_executor, name)
    if name in {"ArenaPreferencePrior", "build_arena_preference_prior"}:
        from civrealm.civ_team.train import arena_preference_prior
        return getattr(arena_preference_prior, name)
    if name in {
        "ArenaTrainingProgramConfig",
        "ArenaProgramPlan",
        "run_arena_training_program",
    }:
        from civrealm.civ_team.train import arena_training_program
        return getattr(arena_training_program, name)
    if name in {
        "BehaviorCloneConfig",
        "build_behavior_clone_examples",
        "train_behavior_clone_executor",
    }:
        from civrealm.civ_team.train import behavior_clone_executor
        return getattr(behavior_clone_executor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
