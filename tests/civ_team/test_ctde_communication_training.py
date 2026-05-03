import torch

from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.nn.communication import read_comm_vector
from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy
from civrealm.civ_team.nn.recording import policy_recording
from civrealm.civ_team.nn.team_features import TEAM_FEATURE_DIM
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.train.ctde import CentralizedTeamCritic
from civrealm.civ_team.train.curriculum_runner import _attach_policy_to_team
from civrealm.civ_team.train.joint_checkpoint import load_ctde_probe_policies
from civrealm.civ_team.train.joint_gate import evaluate_joint_probe_gate
from civrealm.civ_team.train.joint_rollout import make_joint_team_factory
from civrealm.civ_team.train.joint_training import JointRoleTrainer
from civrealm.civ_team.train.ppo import PPOConfig, PPOTrainer, Trajectory


def _ctx(blackboard=None):
    bb = blackboard or TeamBlackboard(civ_id=0)
    bb.begin_turn(3)
    bb.goals = GoalVector(expansion_weight=0.7, military_weight=0.1).normalized()
    return RoleContext(
        observation={
            "city": {11: {"owner": 0, "size": 2}},
            "unit": {101: {"owner": 0}},
            "others_unit": {201: {"owner": 2}},
        },
        info={"turn": 3, "my_player_id": 0},
        blackboard=bb,
        already_planned_actors=set(),
    )


def test_blackboard_learned_messages_are_scoped_and_aggregated():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(5)
    bb.publish_learned_message("strategist", [1.0, 0.0, -1.0, 0.5], confidence=1.0)
    bb.publish_learned_message("governor", [-1.0, 0.0, 1.0, 0.5], confidence=1.0)

    governor_view = read_comm_vector(bb, "governor", comm_dim=4)
    strategist_view = read_comm_vector(bb, "strategist", comm_dim=4)

    assert torch.allclose(governor_view, torch.tensor([1.0, 0.0, -1.0, 0.5]))
    assert torch.allclose(strategist_view, torch.tensor([-1.0, 0.0, 1.0, 0.5]))
    assert bb.learned_message_snapshot()["senders"] == ["governor", "strategist"]


def test_goal_policy_records_comm_and_team_features_and_emits_message():
    bb = TeamBlackboard(civ_id=0)
    bb.publish_learned_message("strategist", [0.25, 0.5, 0.0, -0.25], confidence=1.0)
    policy = GoalConditionedPolicy(
        d_model=16,
        n_heads=2,
        n_layers=1,
        role_name="governor",
        comm_dim=4,
    )
    buf = []
    policy._recorder = buf.append
    try:
        action, score = policy.act(_ctx(bb), ["produce Settlers", "produce Warrior"], deterministic=True)
    finally:
        policy._recorder = None

    snap = buf[-1]
    assert action in {"produce Settlers", "produce Warrior"}
    assert 0.0 <= score <= 1.0
    assert snap["comm_vec"].numel() == 4
    assert snap["team_features"].numel() == TEAM_FEATURE_DIM
    assert snap["role_name"] == "governor"
    assert "governor" in bb.learned_messages


def test_policy_recording_context_captures_without_module_mutation():
    policy = GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="governor")
    buf = []

    with policy_recording(buf.append):
        policy.act(_ctx(), ["produce Settlers", "produce Warrior"], deterministic=True)

    assert buf
    assert not hasattr(policy, "_recorder")


def test_policy_recording_freezes_obs_info_for_replay_consistency():
    policy = GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="governor")
    ctx = _ctx()
    buf = []

    with policy_recording(buf.append):
        policy.act(ctx, ["produce Settlers", "produce Warrior"], deterministic=True)

    snap = buf[-1]
    old_log_prob = snap["old_log_prob"]
    ctx.observation["city"][11]["size"] = 99
    ctx.info["turn"] = 99

    replay_log_prob, _entropy, _value = policy.evaluate(snap)

    assert torch.allclose(old_log_prob, replay_log_prob)
    assert snap["obs"]["city"][11]["size"] == 2
    assert snap["info"]["turn"] == 3


def test_ppo_collect_reports_env_steps_and_recorder_fires():
    policy = GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="governor")

    class OneStepEnv:
        def reset(self):
            return {"city": {11: {"owner": 0}}}, {"turn": 1, "my_player_id": 0}

        def step(self, action):
            assert action == ("city", 11, "produce Settlers")
            return {"city": {11: {"owner": 0}}}, 1.0, True, False, {"turn": 2}

    class PolicyTeam:
        def __init__(self):
            self.blackboard = TeamBlackboard(civ_id=0)
            self.blackboard.begin_turn(1)

        def act(self, obs, info):
            ctx = RoleContext(
                observation=obs,
                info=info,
                blackboard=self.blackboard,
                already_planned_actors=set(),
            )
            policy.act(ctx, ["produce Settlers"], deterministic=True)
            self.blackboard.record_interaction(
                role_name="governor",
                ctrl_type="city",
                actor_id=11,
                action_name="produce Settlers",
                source="tensor_policy",
                score=1.0,
                urgency=0.0,
                proposal_count=1,
                legal_actions=["produce Settlers"],
            )
            return ("city", 11, "produce Settlers")

    traj = PPOTrainer(
        policy,
        PPOConfig(rollout_steps=4),
    ).collect(OneStepEnv(), lambda _env: PolicyTeam(), max_steps=4)

    assert traj.env_steps == 1
    assert traj.recorder_fires == 1
    assert traj.length() == 1


def test_ppo_collect_ignores_policy_snapshot_when_heuristic_wins():
    policy = GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="governor")

    class OneStepEnv:
        def reset(self):
            return {"city": {11: {"owner": 0}}}, {"turn": 1, "my_player_id": 0}

        def step(self, action):
            assert action[0] == "city"
            assert action[1] == 11
            assert action[2] in {"produce Settlers", "produce Warriors"}
            return {"city": {11: {"owner": 0}}}, 1.0, True, False, {"turn": 2}

    class HeuristicWinsTeam:
        def __init__(self):
            self.blackboard = TeamBlackboard(civ_id=0)
            self.blackboard.begin_turn(1)

        def act(self, obs, info):
            ctx = RoleContext(
                observation=obs,
                info=info,
                blackboard=self.blackboard,
                already_planned_actors=set(),
            )
            policy.act(ctx, ["produce Settlers"], deterministic=True)
            self.blackboard.record_interaction(
                role_name="governor",
                ctrl_type="city",
                actor_id=11,
                action_name="produce Warriors",
                source="heuristic",
                score=1.0,
                urgency=0.0,
                proposal_count=2,
                legal_actions=["produce Settlers", "produce Warriors"],
            )
            return ("city", 11, "produce Warriors")

    traj = PPOTrainer(
        policy,
        PPOConfig(rollout_steps=4),
    ).collect(OneStepEnv(), lambda _env: HeuristicWinsTeam(), max_steps=4)

    assert traj.env_steps == 1
    assert traj.recorder_fires == 1
    assert traj.length() == 0


def test_ppo_collect_retargets_repaired_tensor_action_for_training():
    policy = GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="governor")

    class OneStepEnv:
        def reset(self):
            return {"city": {11: {"owner": 0}}}, {"turn": 1, "my_player_id": 0}

        def step(self, action):
            assert action[0] == "city"
            assert action[1] == 11
            assert action[2] in {"produce Settlers", "produce Warriors"}
            return {"city": {11: {"owner": 0}}}, 1.0, True, False, {"turn": 2}

    class RepairedTensorTeam:
        def __init__(self):
            self.blackboard = TeamBlackboard(civ_id=0)
            self.blackboard.begin_turn(1)

        def act(self, obs, info):
            ctx = RoleContext(
                observation=obs,
                info=info,
                blackboard=self.blackboard,
                already_planned_actors=set(),
            )
            legal = ["produce Settlers", "produce Warriors"]
            sampled, _score = policy.act(ctx, legal, deterministic=True)
            repaired = "produce Warriors" if sampled == "produce Settlers" else "produce Settlers"
            self.blackboard.record_interaction(
                role_name="governor",
                ctrl_type="city",
                actor_id=11,
                action_name=repaired,
                source="tensor_policy",
                score=1.0,
                urgency=0.0,
                proposal_count=1,
                legal_actions=legal,
            )
            return ("city", 11, repaired)

    traj = PPOTrainer(
        policy,
        PPOConfig(rollout_steps=4),
    ).collect(OneStepEnv(), lambda _env: RepairedTensorTeam(), max_steps=4)

    assert traj.env_steps == 1
    assert traj.recorder_fires == 1
    assert traj.length() == 1
    assert traj.steps[0]["recorded_action_repaired_for_training"] is True
    assert traj.steps[0]["recorded_action_final_name"] in {"produce Settlers", "produce Warriors"}
    assert traj.steps[0]["recorded_action_final_name"] != traj.steps[0]["recorded_action_original_name"]


def test_ppo_collect_records_real_governor_role_policy_path():
    policy = GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="governor")

    class CityEnv:
        def reset(self):
            return {"city": {11: {"owner": 0, "size": 2}}}, {
                "turn": 1,
                "my_player_id": 0,
                "available_actions": {
                    "city": {
                        11: {
                            "produce Settlers": True,
                            "produce Warriors": True,
                        }
                    }
                },
            }

        def step(self, action):
            assert action[0] == "city"
            assert action[1] == 11
            assert action[2] in {"produce Settlers", "produce Warriors"}
            return {"city": {11: {"owner": 0, "size": 2}}}, 1.0, True, False, {
                "turn": 2,
                "my_player_id": 0,
                "available_actions": {},
            }

    traj = PPOTrainer(
        policy,
        PPOConfig(rollout_steps=2),
    ).collect(CityEnv(), _attach_policy_to_team("governor", policy), max_steps=2)

    assert traj.env_steps == 1
    assert traj.recorder_fires == 1
    assert traj.length() == 1
    assert traj.steps[0]["role_name"] == "governor"


def test_ctde_critic_and_prior_kl_ppo_update_are_opt_in():
    policy = GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="governor")
    critic = CentralizedTeamCritic(input_dim=TEAM_FEATURE_DIM, hidden_dim=32)
    buf = []
    policy._recorder = buf.append
    try:
        policy.act(_ctx(), ["produce Settlers", "produce Warrior"], deterministic=True)
    finally:
        policy._recorder = None
    snap = buf[-1]
    snap["prior_probs"] = torch.tensor([0.85, 0.15])
    snap["old_value"] = critic.value_snapshot(snap).detach()

    values = critic.value_batch([snap, snap])
    assert tuple(values.shape) == (2,)

    trainer = PPOTrainer(
        policy,
        PPOConfig(
            epochs_per_update=1,
            minibatch_size=1,
            prior_kl_coef=0.1,
            target_kl=10.0,
        ),
        centralized_critic=critic,
    )
    stats = trainer.update(Trajectory(
        steps=[snap],
        rewards=[1.0],
        dones=[True],
    ))

    assert stats["steps"] == 1
    assert stats["centralized_critic"] == 1.0
    assert stats["prior_kl"] >= 0.0


def test_joint_role_trainer_shares_ctde_critic_across_roles():
    policies = {
        role: GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name=role)
        for role in ("engineer", "governor")
    }
    trajectories = {}
    for role, policy in policies.items():
        buf = []
        policy._recorder = buf.append
        try:
            policy.act(_ctx(), ["move North", "build city"], deterministic=True)
        finally:
            policy._recorder = None
        snap = buf[-1]
        snap["old_value"] = torch.tensor(0.0)
        trajectories[role] = [Trajectory(steps=[snap], rewards=[1.0], dones=[True])]

    trainer = JointRoleTrainer(
        policies,
        ppo_cfg=PPOConfig(epochs_per_update=1, minibatch_size=1, target_kl=10.0),
    )
    report = trainer.update(trajectories)

    assert report["roles"] == 2.0
    assert report["active_roles"] == 2.0
    assert report["steps"] == 2.0
    assert report["centralized_critic"] == 1.0
    assert trainer.trainers["engineer"].opt is trainer.trainers["governor"].opt


def test_joint_role_trainer_collects_shared_env_rollout_by_selected_role():
    policies = {
        role: GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name=role)
        for role in ("engineer", "governor")
    }

    class TwoStepEnv:
        def __init__(self):
            self.t = 0

        def reset(self):
            self.t = 0
            return {"city": {11: {"owner": 0}}, "unit": {101: {"owner": 0}}}, {
                "turn": 1,
                "my_player_id": 0,
            }

        def step(self, action):
            self.t += 1
            assert action in {
                ("unit", 101, "build city"),
                ("city", 11, "produce Settlers"),
            }
            return (
                {"city": {11: {"owner": 0}}, "unit": {101: {"owner": 0}}},
                1.0,
                self.t >= 2,
                False,
                {"turn": self.t + 1, "my_player_id": 0},
            )

    class AlternatingTeam:
        def __init__(self):
            self.blackboard = TeamBlackboard(civ_id=0)
            self.step = 0

        def act(self, obs, info):
            self.blackboard.begin_turn(info["turn"])
            if self.step == 0:
                role = "engineer"
                action = "build city"
                ctrl = "unit"
                actor = 101
                legal = [action]
            else:
                role = "governor"
                action = "produce Settlers"
                ctrl = "city"
                actor = 11
                legal = [action]
            ctx = RoleContext(
                observation=obs,
                info=info,
                blackboard=self.blackboard,
                already_planned_actors=set(),
            )
            policies[role].act(ctx, legal, deterministic=True)
            self.blackboard.record_interaction(
                role_name=role,
                ctrl_type=ctrl,
                actor_id=actor,
                action_name=action,
                source="tensor_policy",
                score=1.0,
                urgency=0.0,
                proposal_count=1,
                legal_actions=legal,
            )
            self.step += 1
            return (ctrl, actor, action)

    trainer = JointRoleTrainer(
        policies,
        ppo_cfg=PPOConfig(epochs_per_update=1, minibatch_size=2, target_kl=10.0),
    )
    trajectories = trainer.collect(TwoStepEnv(), lambda _env: AlternatingTeam(), max_steps=2)

    assert trajectories["engineer"][0].length() == 1
    assert trajectories["governor"][0].length() == 1
    assert trajectories["engineer"][0].recorder_fires == 1
    assert trajectories["governor"][0].recorder_fires == 1

    report = trainer.update(trajectories)

    assert report["active_roles"] == 2.0
    assert report["steps"] == 2.0
    assert report["centralized_critic"] == 1.0


def test_joint_role_rollout_retargets_repaired_tensor_action():
    policies = {
        "engineer": GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="engineer")
    }

    class RepairEnv:
        def reset(self):
            return {"unit": {101: {"owner": 0}}}, {"turn": 1, "my_player_id": 0}

        def step(self, action):
            assert action in {
                ("unit", 101, "move North"),
                ("unit", 101, "move East"),
            }
            return {"unit": {101: {"owner": 0}}}, 1.0, True, False, {
                "turn": 2,
                "my_player_id": 0,
            }

    class RepairingTeam:
        def __init__(self):
            self.blackboard = TeamBlackboard(civ_id=0)

        def act(self, obs, info):
            self.blackboard.begin_turn(info["turn"])
            legal = ["move North", "move East"]
            ctx = RoleContext(
                observation=obs,
                info=info,
                blackboard=self.blackboard,
                already_planned_actors=set(),
            )
            sampled, _score = policies["engineer"].act(ctx, legal, deterministic=True)
            final = "move East" if sampled == "move North" else "move North"
            self.blackboard.record_interaction(
                role_name="engineer",
                ctrl_type="unit",
                actor_id=101,
                action_name=final,
                source="tensor_policy",
                score=1.0,
                urgency=0.0,
                proposal_count=1,
                legal_actions=legal,
            )
            return ("unit", 101, final)

    trainer = JointRoleTrainer(
        policies,
        ppo_cfg=PPOConfig(epochs_per_update=1, minibatch_size=1, target_kl=10.0),
    )
    trajectories = trainer.collect(RepairEnv(), lambda _env: RepairingTeam(), max_steps=1)
    traj = trajectories["engineer"][0]

    assert traj.length() == 1
    assert traj.repaired_action_records == 1
    assert traj.steps[0]["recorded_action_repaired_for_training"] is True
    assert traj.steps[0]["recorded_action_final_name"] in {"move North", "move East"}
    assert traj.tensor_policy_snapshot_misses == 0


def test_joint_rollout_attaches_multiple_policies_to_real_civteam():
    policies = {
        role: GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name=role)
        for role in ("engineer", "governor")
    }

    class ScriptedSurfaceEnv:
        def __init__(self):
            self.t = 0

        def reset(self):
            self.t = 0
            return {
                "unit": {101: {"owner": 0, "type_name": "Settlers"}},
            }, {
                "turn": 1,
                "my_player_id": 0,
                "available_actions": {"unit": {101: {"build city": True}}},
            }

        def step(self, action):
            self.t += 1
            if self.t == 1:
                assert action == ("unit", 101, "build city")
                return {
                    "city": {11: {"owner": 0, "size": 1}},
                }, 1.0, False, False, {
                    "turn": 2,
                    "my_player_id": 0,
                    "available_actions": {"city": {11: {"produce Warriors": True}}},
                }
            assert action == ("city", 11, "produce Warriors")
            return {
                "city": {11: {"owner": 0, "size": 1}},
            }, 1.0, True, False, {
                "turn": 3,
                "my_player_id": 0,
                "available_actions": {},
            }

    trainer = JointRoleTrainer(
        policies,
        ppo_cfg=PPOConfig(epochs_per_update=1, minibatch_size=2, target_kl=10.0),
    )
    trajectories = trainer.collect(
        ScriptedSurfaceEnv(),
        make_joint_team_factory(policies),
        max_steps=2,
    )

    assert trajectories["engineer"][0].length() == 1
    assert trajectories["governor"][0].length() == 1
    assert trajectories["engineer"][0].recorder_fires == 1
    assert trajectories["governor"][0].recorder_fires == 1


def test_joint_probe_gate_accepts_healthy_ctde_report_and_flags_regressions():
    report = {
        "config": {"roles": ["engineer", "governor"]},
        "joint_update": {
            "active_roles": 2.0,
            "steps": 6.0,
            "recorder_fires": 6.0,
            "batch_group_efficiency": 1.2,
            "mean_kl": 0.1,
            "early_stop_rate": 0.0,
            "repaired_action_rate": 0.0,
            "mean_action_accuracy": 1.0,
        },
        "comparison": {"single_role_steps": 6},
    }

    assert evaluate_joint_probe_gate(report)["ok"] is True

    report["joint_update"]["active_roles"] = 1.0
    gate = evaluate_joint_probe_gate(report)

    assert gate["ok"] is False
    assert "not_all_roles_active" in gate["findings"]


def test_joint_probe_gate_flags_high_repair_rate_and_low_action_accuracy():
    report = {
        "config": {"roles": ["engineer", "governor"]},
        "joint_update": {
            "active_roles": 2.0,
            "steps": 8.0,
            "recorder_fires": 8.0,
            "batch_group_efficiency": 1.1,
            "mean_kl": 0.1,
            "early_stop_rate": 0.0,
            "repaired_action_rate": 0.75,
            "mean_action_accuracy": 0.25,
        },
        "comparison": {"single_role_steps": 8},
    }

    gate = evaluate_joint_probe_gate(report)

    assert gate["ok"] is False
    assert "repaired_action_rate_above_ceiling" in gate["findings"]
    assert "action_accuracy_below_floor" in gate["findings"]


def test_ctde_probe_checkpoint_loader_requires_passed_gates(tmp_path):
    policy = GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="engineer")
    torch.save(policy.state_dict(), tmp_path / "engineer_ctde_probe.pt")
    (tmp_path / "manifest.json").write_text(
        """{
          "config": {"roles": ["engineer"], "d_model": 16, "n_heads": 2, "n_layers": 1},
          "pre_gate": {"ok": true},
          "post_gate": {"ok": false}
        }""",
        encoding="utf-8",
    )

    loaded, status = load_ctde_probe_policies(tmp_path, roles=("engineer",))

    assert loaded == {}
    assert status["gate"] == "failed"

    (tmp_path / "manifest.json").write_text(
        """{
          "config": {"roles": ["engineer"], "d_model": 16, "n_heads": 2, "n_layers": 1},
          "pre_gate": {"ok": true},
          "post_gate": {"ok": true}
        }""",
        encoding="utf-8",
    )

    loaded, status = load_ctde_probe_policies(tmp_path, roles=("engineer", "governor"))

    assert sorted(loaded) == ["engineer"]
    assert loaded["engineer"].role_name == "engineer"
    assert status["gate"] == "passed"
    assert status["engineer.checkpoint"] == "loaded"
    assert status["governor.checkpoint"] == "missing"
