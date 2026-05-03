import json

import pytest

from civrealm.civ_team.train.jax_replay import (
    generalized_advantage_estimate,
    to_replay_batch,
)
from civrealm.civ_team.train.behavior_clone_executor import (
    BehaviorCloneConfig,
    build_behavior_clone_examples,
    train_behavior_clone_executor,
)
from civrealm.civ_team.train.city_timing_traces import (
    default_city_timing_surfaces,
    stage2_city_timing_surfaces,
    write_city_timing_trace,
)
from civrealm.civ_team.train.expansion_timing_traces import (
    default_settlement_surfaces,
    stage2_settlement_surfaces,
    write_expansion_timing_trace,
    write_stage2_expansion_timing_trace,
)
from civrealm.civ_team.train.stage2_trace_filter import (
    Stage2TraceFilterConfig,
    filter_stage2_traces,
)
from civrealm.civ_team.train.hierarchy import (
    EXECUTOR_FEATURE_NAMES,
    action_category,
    executor_feature_names,
    executor_features_from_record,
)
from civrealm.civ_team.train.goal_reward import goal_attainment_bonus
from civrealm.civ_team.train.curriculum_runner import (
    bounded_curriculum,
    diagnostic_custom_curriculum,
    jsonl_event_logger,
    run_curriculum,
)
from civrealm.civ_team.envs import Curriculum, CurriculumStage
from civrealm.civ_team.envs.role_env import RoleMinitaskEnv
from civrealm.envs.freeciv_base_env import FreecivBaseEnv
from civrealm.civ_team.train.ppo import (
    PPOConfig,
    PPOTrainer,
    Trajectory,
    _approx_kl,
    _normalize_advantages,
    _snapshot_groups,
)
from civrealm.civ_team.train.arena_preference_prior import build_arena_preference_prior
from civrealm.civ_team.nn.command_policy import RoleCommandPolicyAdapter, _unit_actor_context
from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy, encode_goal
from civrealm.civ_team.blackboard import TeamBlackboard, GoalVector
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.roles.spatial_memory import unit_route_context
from civrealm.civ_team.train.offline_distill import DistillConfig, train_trace_router
from civrealm.civ_team.train.trace_dataset import (
    ROLE_ORDER,
    SOURCE_ORDER,
    TracePolicyDataset,
    load_trace_jsonl,
    records_to_examples,
)


def _record(role="governor", source="heuristic"):
    return {
        "type": "action",
        "turn": 2,
        "role": role,
        "source": source,
        "score": 0.7,
        "urgency": 0.1,
        "proposal_count": 3,
        "goal": {
            "expansion": 0.4,
            "military": 0.2,
            "tech": 0.3,
            "diplomacy": 0.1,
        },
        "foreign_relations": {
            "2": {"threat": 0.5, "trust": 0.4},
        },
        "fronts": {"max_threat": 0.5},
        "strategic_flags": {"need_defense": True, "need_diplomacy": False},
        "action": {
            "ctrl_type": "city",
            "actor_id": 11,
            "action_name": "produce Granary",
        },
        "legal_actions": ["produce Granary", "produce Settlers"],
    }


def test_trace_dataset_loads_jsonl_and_builds_feature_vectors(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps(_record()) + "\n", encoding="utf-8")

    records = load_trace_jsonl(path)
    dataset = TracePolicyDataset(paths=[path], tensor=False)
    item = dataset[0]

    assert len(records) == 1
    assert len(dataset) == 1
    assert len(item["state_features"]) > 8
    assert len(item["proposal_features"]) > len(item["state_features"])
    assert item["role_index"] == ROLE_ORDER.index("governor")
    assert item["source_index"] == SOURCE_ORDER.index("heuristic")


def test_jax_replay_uses_jax_when_available_and_numpy_otherwise():
    examples = records_to_examples([_record()])

    batch = to_replay_batch(examples, prefer_jax=False)
    adv, returns, backend = generalized_advantage_estimate(
        rewards=[1.0, 0.5],
        values=[0.2, 0.1],
        dones=[False, True],
        prefer_jax=False,
    )

    assert batch.backend == "numpy"
    assert backend == "numpy"
    assert batch.state_features.shape[0] == 1
    assert len(adv) == 2
    assert len(returns) == 2


def test_goal_attainment_reward_shaping_rewards_matching_expansion_goal():
    goal = GoalVector(
        expansion_weight=0.85,
        military_weight=0.05,
        tech_weight=0.05,
        diplomacy_weight=0.05,
    )

    bonus = goal_attainment_bonus(
        {"city": {1: {"owner": 0}}},
        {"my_player_id": 0},
        {"city": {1: {"owner": 0}, 2: {"owner": 0}}},
        {"my_player_id": 0},
        goal,
        action=("unit", 7, "build city"),
    )

    assert bonus > 0.8


def test_goal_attainment_reward_shaping_rewards_matching_military_goal():
    goal = GoalVector(
        expansion_weight=0.05,
        military_weight=0.85,
        tech_weight=0.05,
        diplomacy_weight=0.05,
    )

    bonus = goal_attainment_bonus(
        {"unit": {1: {"owner": 0}}, "others_unit": {9: {"owner": 2}, 10: {"owner": 2}}},
        {"my_player_id": 0},
        {"unit": {1: {"owner": 0}}, "others_unit": {10: {"owner": 2}}},
        {"my_player_id": 0},
        goal,
        action=("unit", 1, "fortify"),
    )

    assert bonus > 0.5


def test_ppo_goal_shaping_is_disabled_by_default():
    cfg = PPOConfig()

    assert cfg.goal_shaping_coef == 0.0
    assert cfg.goal_shaping_max_abs == 1.0


def test_curriculum_runner_can_bound_soak_stages_and_write_metrics(tmp_path):
    curriculum = Curriculum(stages=[
        CurriculumStage(
            name="easy",
            role="governor",
            minitasks=["development_citytile_wonder"],
            episodes=16,
            max_steps=512,
            eval_window=8,
        ),
        CurriculumStage(
            name="normal",
            role="governor",
            minitasks=["development_citytile_wonder"],
            episodes=24,
            max_steps=1024,
            eval_window=8,
        ),
    ])

    bounded = bounded_curriculum(
        curriculum,
        max_stages=1,
        episodes=4,
        max_steps=32,
    )

    assert len(bounded.stages) == 1
    assert bounded.stages[0].episodes == 4
    assert bounded.stages[0].max_steps == 32
    assert bounded.stages[0].eval_window == 4
    assert curriculum.stages[0].episodes == 16

    log_path = tmp_path / "metrics.jsonl"
    log = jsonl_event_logger(log_path)
    log({"stage": "easy", "steps": 3, "mean_group_size": 1.5})

    row = json.loads(log_path.read_text(encoding="utf-8"))
    assert row["steps"] == 3
    assert row["mean_group_size"] == 1.5


def test_curriculum_runner_custom_policy_surface_collects_policy_steps():
    policy = GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="governor")
    events = []
    reports = run_curriculum(
        "governor",
        curriculum=diagnostic_custom_curriculum(
            "governor",
            "ppo_governor_policy_surface_v1",
            episodes=2,
            max_steps=4,
        ),
        ppo_config=PPOConfig(
            rollout_steps=4,
            epochs_per_update=1,
            minibatch_size=2,
            target_kl=10.0,
        ),
        policy=policy,
        rollouts_per_update=2,
        source_policy="prefer_model",
        on_event=events.append,
    )

    assert reports[0].stage_name == "governor_ppo_governor_policy_surface_v1"
    assert events
    assert events[0]["event"] == "rollout_start"
    metrics = [event for event in events if "mean_group_size" in event][-1]
    assert metrics["steps"] > 0
    assert metrics["recorder_fires"] >= metrics["steps"]
    assert metrics["env_steps"] > 0
    assert "mean_group_size" in metrics


def test_role_minitask_close_tolerates_partially_initialized_env():
    class PartialEnv:
        def close(self):
            raise AttributeError("'NoneType' object has no attribute 'start'")

    env = RoleMinitaskEnv("governor", "development_citytile_wonder")
    env._env = PartialEnv()

    env.close()

    assert env._env is None
    assert env._team is None
    assert isinstance(env._last_close_error, AttributeError)


def test_role_minitask_passes_client_port_to_env_constructor(monkeypatch):
    made = {}

    class FakeRawEnv:
        def reset(self, **kwargs):
            made["reset_kwargs"] = kwargs
            return {}, {"available_actions": {}, "turn": 1}

        def close(self):
            pass

    class FakeWrapper:
        def __init__(self, env):
            self.env = env

        def reset(self, **kwargs):
            return self.env.reset(**kwargs)

        def close(self):
            self.env.close()

    def fake_make(name, **kwargs):
        made["name"] = name
        made["make_kwargs"] = kwargs
        return FakeRawEnv()

    monkeypatch.setattr("civrealm.civ_team.envs.role_env.gymnasium.make", fake_make)
    monkeypatch.setattr("civrealm.civ_team.envs.role_env.LLMWrapper", FakeWrapper)
    monkeypatch.setattr("civrealm.civ_team.envs.role_env.CivTeam", lambda **kwargs: object())

    env = RoleMinitaskEnv(
        "governor",
        "development_citytile_wonder",
        client_port=6341,
        freeciv_timeouts={"begin_turn_timeout": 7, "server_timeout": 5},
    )
    env.reset()

    assert made["name"] == "civrealm/FreecivMinitask-v0"
    assert made["make_kwargs"] == {
        "client_port": 6341,
        "timeouts": {"begin_turn_timeout": 7, "server_timeout": 5},
    }
    assert "client_port" not in made["reset_kwargs"]
    assert made["reset_kwargs"]["minitask_pattern"]["type"] == "development_citytile_wonder"


def test_role_minitask_reset_retries_after_transient_failure(monkeypatch):
    calls = {"reset": 0, "sleep": 0}

    class FakeRawEnv:
        def reset(self, **kwargs):
            calls["reset"] += 1
            if calls["reset"] == 1:
                raise RuntimeError("transient begin-turn failure")
            return {}, {"available_actions": {}, "turn": 1}

        def close(self):
            pass

    class FakeWrapper:
        def __init__(self, env):
            self.env = env

        def reset(self, **kwargs):
            return self.env.reset(**kwargs)

        def close(self):
            self.env.close()

    monkeypatch.setattr(
        "civrealm.civ_team.envs.role_env.gymnasium.make",
        lambda *args, **kwargs: FakeRawEnv(),
    )
    monkeypatch.setattr("civrealm.civ_team.envs.role_env.LLMWrapper", FakeWrapper)
    monkeypatch.setattr("civrealm.civ_team.envs.role_env.CivTeam", lambda **kwargs: object())
    monkeypatch.setattr(
        "civrealm.civ_team.envs.role_env.time.sleep",
        lambda seconds: calls.__setitem__("sleep", calls["sleep"] + 1),
    )

    env = RoleMinitaskEnv(
        "governor",
        "development_citytile_wonder",
        reset_retries=2,
        reset_backoff_seconds=0.1,
    )
    obs, info = env.reset()

    assert obs == {}
    assert info["turn"] == 1
    assert calls["reset"] == 2
    assert calls["sleep"] == 1
    assert env._reset_failures[0]["error_type"] == "RuntimeError"


def test_freeciv_base_reset_honors_constructor_client_port(monkeypatch):
    class FakeController:
        client_port = None

        def reset_civ_controller(self, client_port):
            self.client_port = client_port

        def init_network(self):
            pass

    env = object.__new__(FreecivBaseEnv)
    env.running = False
    env.client_port = 6341
    env.civ_controller = FakeController()
    env._get_info_and_observation = lambda: ({"available_actions": {}, "turn": 1}, {})

    monkeypatch.setattr(
        "civrealm.envs.freeciv_base_env.Ports.get",
        lambda: (_ for _ in ()).throw(AssertionError("Ports.get should not run")),
    )

    _obs, _info = FreecivBaseEnv.reset(env)

    assert env.civ_controller.client_port == 6341
    assert env.running is True


def test_civ_controller_uses_instance_timeouts_for_watchdogs():
    from civrealm.freeciv.civ_controller import CivController

    calls = []

    class FakeLoop:
        def call_later(self, delay, callback):
            calls.append(delay)
            return object()

    class FakeWs:
        def __init__(self):
            self.server_timeout_handle = None
            self.begin_turn_timeout_handle = None
            self.wait_for_timeout_handle = None

        def get_ioloop(self):
            return FakeLoop()

    class FakeClState:
        def login(self):
            pass

    controller = object.__new__(CivController)
    controller.visualize = False
    controller.ws_client = FakeWs()
    controller.clstate = FakeClState()
    controller.timeouts = {
        "server_timeout": 3,
        "begin_turn_timeout": 4,
        "wait_for_timeout": 5,
    }

    CivController.init_game(controller)

    assert calls == [3, 4]


def test_curriculum_runner_emits_rollout_error_before_reraising(monkeypatch):
    policy = GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="governor")
    events = []

    def fail_collect(self, env, attach, max_steps=None):
        raise RuntimeError("synthetic reset failure")

    monkeypatch.setattr(PPOTrainer, "collect", fail_collect)

    with pytest.raises(RuntimeError, match="synthetic reset failure"):
        run_curriculum(
            "governor",
            curriculum=diagnostic_custom_curriculum(
                "governor",
                "ppo_governor_policy_surface_v1",
                episodes=1,
                max_steps=1,
            ),
            ppo_config=PPOConfig(),
            policy=policy,
            on_event=events.append,
        )

    errors = [event for event in events if event.get("event") == "rollout_error"]
    assert errors
    assert errors[0]["error_type"] == "RuntimeError"
    assert errors[0]["surface"]["custom_id"] == "ppo_governor_policy_surface_v1"


def test_curriculum_runner_can_continue_after_rollout_error(monkeypatch):
    policy = GoalConditionedPolicy(d_model=16, n_heads=2, n_layers=1, role_name="governor")
    events = []
    calls = {"n": 0}
    original_collect = PPOTrainer.collect

    def sometimes_fail(self, env, attach, max_steps=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("synthetic intermittent reset failure")
        return original_collect(self, env, attach, max_steps=max_steps)

    monkeypatch.setattr(PPOTrainer, "collect", sometimes_fail)

    reports = run_curriculum(
        "governor",
        curriculum=diagnostic_custom_curriculum(
            "governor",
            "ppo_governor_policy_surface_v1",
            episodes=3,
            max_steps=2,
        ),
        ppo_config=PPOConfig(
            rollout_steps=2,
            epochs_per_update=1,
            minibatch_size=2,
            target_kl=10.0,
        ),
        policy=policy,
        rollouts_per_update=3,
        continue_on_rollout_error=True,
        on_event=events.append,
    )

    metrics = [event for event in events if "mean_group_size" in event][-1]
    errors = [event for event in events if event.get("event") == "rollout_error"]
    assert reports[0].metrics
    assert errors
    assert metrics["steps"] > 0
    assert metrics["rollout_errors"] == 1


def test_goal_conditioned_policy_batch_evaluate_matches_single_evaluate():
    torch = pytest.importorskip("torch")
    policy = GoalConditionedPolicy(d_model=16, n_heads=4, n_layers=1)
    goal = encode_goal(GoalVector(expansion_weight=0.8))
    snaps = [
        {
            "obs": {"city": {1: {"owner": 0, "size": 2}}},
            "info": {"turn": 1, "my_player_id": 0},
            "goal_vec": goal,
            "legal": ["produce Settlers", "produce Warriors"],
            "action_idx": 0,
        },
        {
            "obs": {"city": {1: {"owner": 0, "size": 3}}},
            "info": {"turn": 2, "my_player_id": 0},
            "goal_vec": goal,
            "legal": ["produce Settlers", "produce Warriors"],
            "action_idx": 1,
        },
    ]

    single = [policy.evaluate(snap) for snap in snaps]
    batched = policy.evaluate_batch(snaps)
    log_probs, entropies, values, log_dist = policy.evaluate_batch_distribution(snaps)

    assert torch.allclose(torch.stack([row[0] for row in single]), batched[0], atol=1e-6)
    assert torch.allclose(torch.stack([row[1] for row in single]), batched[1], atol=1e-6)
    assert torch.allclose(torch.stack([row[2] for row in single]), batched[2], atol=1e-6)
    assert torch.allclose(log_probs, batched[0])
    assert torch.allclose(entropies, batched[1])
    assert torch.allclose(values, batched[2])
    assert torch.allclose(log_dist.exp().sum(dim=-1), torch.ones(len(snaps)))


def test_goal_conditioned_policy_batch_evaluate_reaches_encoder_with_b_gt_one():
    torch = pytest.importorskip("torch")
    policy = GoalConditionedPolicy(d_model=16, n_heads=4, n_layers=1)
    goal = encode_goal(GoalVector(expansion_weight=0.8))
    seen_batches = []
    original_forward = policy.state_enc.forward

    def capture_forward(units, cities, enemies_u, enemies_c, scalars):
        seen_batches.append(int(scalars.shape[0]))
        return original_forward(units, cities, enemies_u, enemies_c, scalars)

    policy.state_enc.forward = capture_forward
    snaps = [
        {
            "obs": {"city": {idx: {"owner": 0, "size": idx}}},
            "info": {"turn": idx, "my_player_id": 0},
            "goal_vec": goal,
            "legal": ["produce Settlers", "produce Warriors"],
            "action_idx": idx % 2,
        }
        for idx in (1, 2, 3)
    ]

    policy.evaluate_batch(snaps)

    assert seen_batches == [3]


def test_ppo_approx_kl_uses_nonnegative_ratio_formula():
    torch = pytest.importorskip("torch")
    old = torch.tensor([-1.0, -2.0])
    new = torch.tensor([-1.0, -1.5])

    kl = _approx_kl(old, new)

    assert torch.all(kl >= 0)
    assert kl[0].item() == pytest.approx(0.0)


def test_ppo_update_many_normalizes_across_trajectory_buffer():
    torch = pytest.importorskip("torch")
    policy = GoalConditionedPolicy(d_model=16, n_heads=4, n_layers=1)
    goal = encode_goal(GoalVector(expansion_weight=0.8))
    base = {
        "obs": {"city": {1: {"owner": 0, "size": 2}}},
        "info": {"turn": 1, "my_player_id": 0},
        "goal_vec": goal,
        "legal": ["produce Settlers", "produce Warriors"],
    }
    snaps = [{**base, "action_idx": 0}, {**base, "action_idx": 1}]
    with torch.no_grad():
        for snap in snaps:
            lp, _ent, value = policy.evaluate(snap)
            snap["old_log_prob"] = lp.detach()
            snap["old_value"] = value.detach()
    trajectories = [
        Trajectory(steps=[snaps[0]], rewards=[1.0], dones=[True]),
        Trajectory(steps=[snaps[1]], rewards=[-0.5], dones=[True]),
    ]

    report = PPOTrainer(policy, PPOConfig(epochs_per_update=1, minibatch_size=2)).update_many(trajectories)

    assert report["steps"] == 2
    assert report["trajectories"] == 2
    assert report["kl"] >= 0.0
    assert report["mean_group_size"] >= 1.0
    assert report["adv_mean_before_norm"] != pytest.approx(0.0)
    assert _normalize_advantages(torch.tensor([1.0, -0.5])).mean().item() == pytest.approx(0.0)


def test_ppo_reports_same_legal_grouping_efficiency():
    goal = encode_goal(GoalVector())
    base = {
        "obs": {},
        "info": {"turn": 1},
        "goal_vec": goal,
        "legal": ["a", "b"],
        "action_idx": 0,
    }
    steps = [
        dict(base),
        dict(base),
        {**base, "legal": ["c", "d"]},
    ]

    groups = _snapshot_groups(steps, [0, 1, 2])

    assert sorted(len(group) for group in groups) == [1, 2]


def test_offline_distill_handles_empty_trace_without_env_compute(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")

    report = train_trace_router(
        [path],
        DistillConfig(epochs=1, batch_size=1),
    )

    assert report == {"examples": 0.0, "epochs": 0.0}


def test_behavior_clone_examples_rank_legal_teacher_actions():
    examples = build_behavior_clone_examples([_record()], teacher_sources=["heuristic"])

    assert len(examples) == 1
    assert examples[0].legal_actions == ["produce Granary", "produce Settlers"]
    assert examples[0].target_index == 0
    assert examples[0].target_origin == "teacher"
    assert len(examples[0].candidate_features) == 2


def test_behavior_clone_can_relabel_targets_for_training_objective():
    record = {
        **_record(),
        "fronts": {"max_threat": 0.0},
        "strategic_flags": {"need_defense": False, "need_diplomacy": False},
        "action": {
            "ctrl_type": "city",
            "actor_id": 11,
            "action_name": "produce Barracks",
        },
        "legal_actions": ["produce Barracks", "produce Settlers"],
    }

    examples = build_behavior_clone_examples(
        [record],
        teacher_sources=["heuristic"],
        objective_id="peaceful_expansion",
        objective_relabel_margin=0.1,
    )

    assert len(examples) == 1
    assert examples[0].target_index == 1
    assert examples[0].target_origin == "objective:peaceful_expansion"


def test_behavior_clone_keeps_defense_target_when_threat_is_active():
    record = {
        **_record(),
        "action": {
            "ctrl_type": "city",
            "actor_id": 11,
            "action_name": "produce Barracks",
        },
        "legal_actions": ["produce Barracks", "produce Settlers"],
    }

    examples = build_behavior_clone_examples(
        [record],
        teacher_sources=["heuristic"],
        objective_id="peaceful_expansion",
        objective_relabel_margin=0.1,
    )

    assert len(examples) == 1
    assert examples[0].target_index == 0
    assert examples[0].target_origin == "teacher"


def test_city_timing_trace_generator_teaches_safe_growth_and_threat_defense(tmp_path):
    trace_path = tmp_path / "city_timing.jsonl"
    report = write_city_timing_trace(trace_path, repeat=1)
    records = load_trace_jsonl(trace_path)
    examples = build_behavior_clone_examples(
        records,
        teacher_sources=["city_timing_teacher"],
    )
    by_name = {
        record["goal"]["notes"].split(": ", 1)[1]: example
        for record, example in zip(records, examples)
    }

    assert report["records"] == len(default_city_timing_surfaces())
    assert by_name["founding_safe_settler_queue"].legal_actions[
        by_name["founding_safe_settler_queue"].target_index
    ] == "produce Settlers"
    assert by_name["visible_threat_defense"].legal_actions[
        by_name["visible_threat_defense"].target_index
    ] == "produce Barracks"
    assert by_name["seed818_size1_keep_settler_queue_after_city2"].legal_actions[
        by_name["seed818_size1_keep_settler_queue_after_city2"].target_index
    ] == "produce Settlers"
    assert by_name["seed818_size1_defense_exception"].legal_actions[
        by_name["seed818_size1_defense_exception"].target_index
    ] == "produce Barracks"
    assert by_name["moderate_threat_keep_third_city_timing"].legal_actions[
        by_name["moderate_threat_keep_third_city_timing"].target_index
    ] == "produce Settlers"
    small_city = by_name["small_city_after_safety_filter"]
    assert small_city.legal_actions == ["produce Warriors", "produce Coinage"]
    assert small_city.legal_actions[small_city.target_index] == "produce Warriors"


def test_expansion_timing_trace_teaches_engineer_and_governor(tmp_path):
    trace_path = tmp_path / "expansion_timing.jsonl"
    report = write_expansion_timing_trace(trace_path, repeat=1)
    records = load_trace_jsonl(trace_path)
    examples = build_behavior_clone_examples(
        records,
        teacher_sources=["expansion_timing_teacher"],
    )
    categories = {
        action_category(ex.ctrl_type, ex.legal_actions[ex.target_index])
        for ex in examples
    }

    assert report["records"] == (
        len(default_settlement_surfaces()) + len(default_city_timing_surfaces())
    )
    assert {"engineer", "governor"}.issubset({ex.role for ex in examples})
    assert {"settlement", "city_growth"}.issubset(categories)
    by_name = {
        record["goal"]["notes"].split(": ", 1)[1]: example
        for record, example in zip(records, examples)
    }
    assert by_name["moderate_threat_settler_continue_frontier"].legal_actions[
        by_name["moderate_threat_settler_continue_frontier"].target_index
    ] == "move West"
    assert by_name["late_safe_third_city_found_now"].legal_actions[
        by_name["late_safe_third_city_found_now"].target_index
    ] == "build city"


def test_stage2_expansion_trace_teaches_fourth_city_and_wonder_timing(tmp_path):
    trace_path = tmp_path / "stage2_expansion_timing.jsonl"
    report = write_stage2_expansion_timing_trace(trace_path, repeat=1)
    records = load_trace_jsonl(trace_path)
    examples = build_behavior_clone_examples(
        records,
        teacher_sources=["stage2_expansion_timing_teacher"],
    )
    by_name = {
        record["goal"]["notes"].split(": ", 1)[1]: example
        for record, example in zip(records, examples)
    }

    assert report["records"] == (
        len(stage2_settlement_surfaces()) + len(stage2_city_timing_surfaces())
    )
    assert {record.get("stage") for record in records} == {"2"}
    assert {record.get("training_stage") for record in records} == {"stage2"}
    assert by_name["third_city_settler_founds_fourth_city"].legal_actions[
        by_name["third_city_settler_founds_fourth_city"].target_index
    ] == "build city"
    assert by_name["third_city_safe_queue_fourth_settler"].legal_actions[
        by_name["third_city_safe_queue_fourth_settler"].target_index
    ] == "produce Settlers"
    assert by_name["four_cities_start_first_wonder"].legal_actions[
        by_name["four_cities_start_first_wonder"].target_index
    ] == "produce Pyramids"
    assert by_name["post_fourth_keep_fifth_city_settler_queue"].legal_actions[
        by_name["post_fourth_keep_fifth_city_settler_queue"].target_index
    ] == "produce Settlers"
    assert by_name["post_fourth_new_city_delay_granary_until_fifth_city"].legal_actions[
        by_name["post_fourth_new_city_delay_granary_until_fifth_city"].target_index
    ] == "produce Settlers"
    assert by_name["post_fourth_no_reliable_target_keep_settler_moving"].legal_actions[
        by_name["post_fourth_no_reliable_target_keep_settler_moving"].target_index
    ] == "move West"
    assert by_name["post_fourth_no_reliable_target_avoid_worker_jobs"].legal_actions[
        by_name["post_fourth_no_reliable_target_avoid_worker_jobs"].target_index
    ] == "move SouthWest"
    assert action_category("city", "produce Pyramids") == "city_economy"


def test_arena_preference_prior_can_relabel_training_targets(tmp_path):
    report_path = tmp_path / "arena.json"
    report_path.write_text(json.dumps({
        "roles": {
            "governor": {
                "objective_id": "peaceful_expansion",
                "quest_reward_delta": 8.0,
                "learned_action_counts": {"build_settler": 12},
                "baseline_action_counts": {"grow_city": 12},
            }
        }
    }), encoding="utf-8")
    prior = build_arena_preference_prior([report_path])
    record = {
        **_record(),
        "action": {
            "ctrl_type": "city",
            "actor_id": 11,
            "action_name": "produce Barracks",
        },
        "legal_actions": ["produce Barracks", "produce Settlers"],
    }

    examples = build_behavior_clone_examples(
        [record],
        teacher_sources=["heuristic"],
        arena_prior=prior,
        arena_prior_weight=1.0,
        objective_relabel_margin=0.05,
    )

    assert prior.action_score("governor", "city", "produce Settlers") > 0.0
    assert examples[0].target_index == 1
    assert examples[0].target_origin == "arena_prior"


def test_behavior_clone_trains_from_teacher_trace_without_env_compute(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps(_record()) + "\n", encoding="utf-8")

    report = train_behavior_clone_executor(
        [path],
        BehaviorCloneConfig(epochs=1, lr=1e-3),
        teacher_sources=["heuristic"],
        roles=["governor"],
    )

    assert report["examples"] == 1
    assert report["target_origin_counts"] == {"teacher": 1}
    assert report["role_counts"] == {"governor": 1}
    assert report["category_counts"] == {"city_growth": 1}
    assert 0.0 <= report["action_accuracy"] <= 1.0


def test_behavior_clone_can_resume_and_report_validation_metrics(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "trace.jsonl"
    records = [
        _record(role="governor"),
        _record(role="engineer"),
        {
            **_record(role="engineer"),
            "action": {
                "ctrl_type": "unit",
                "actor_id": 3,
                "action_name": "build city",
            },
            "legal_actions": ["move North", "build city", "build road"],
        },
    ]
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
    ckpt = tmp_path / "executor.pt"

    first = train_behavior_clone_executor(
        [path],
        BehaviorCloneConfig(epochs=1, checkpoint_path=str(ckpt)),
        teacher_sources=["heuristic"],
    )
    second = train_behavior_clone_executor(
        [path],
        BehaviorCloneConfig(
            epochs=1,
            checkpoint_path=str(ckpt),
            init_checkpoint_path=str(ckpt),
            validation_fraction=0.34,
            seed=1,
        ),
        teacher_sources=["heuristic"],
    )

    assert first["examples"] == 3
    assert second["checkpoint_loaded"] == "loaded"
    assert second["train_examples"] >= 1
    assert second["validation_examples"] >= 1
    assert "category_accuracy" in second["validation"]


def test_behavior_clone_can_balance_sparse_action_categories(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "trace.jsonl"
    settlement = {
        **_record(role="engineer"),
        "action": {
            "ctrl_type": "unit",
            "actor_id": 3,
            "action_name": "build city",
        },
        "legal_actions": ["move North", "build city", "build road"],
    }
    growth_records = [_record(role="governor") for _ in range(5)]
    path.write_text(
        "\n".join(json.dumps(record) for record in [settlement, *growth_records]) + "\n",
        encoding="utf-8",
    )

    report = train_behavior_clone_executor(
        [path],
        BehaviorCloneConfig(epochs=1, category_balance_target=3, seed=7),
        teacher_sources=["heuristic"],
    )

    assert report["examples"] == 6
    assert report["category_counts"] == {"settlement": 1, "city_growth": 5}
    assert report["optimizer_examples"] == 6
    assert report["optimizer_category_counts"] == {
        "city_growth": 3,
        "settlement": 3,
    }
    assert report["category_balance_target"] == 3


def test_stage2_trace_filter_tags_qualifying_reports_for_weighted_bc(tmp_path):
    trace_path = tmp_path / "qualified.jsonl"
    report_path = tmp_path / "qualified.json"
    out_path = tmp_path / "stage2_filtered.jsonl"
    record = {
        **_record(role="governor", source="tensor_policy"),
        "turn": 31,
        "action": {
            "ctrl_type": "city",
            "actor_id": 11,
            "action_name": "produce Settlers",
        },
        "legal_actions": ["produce Settlers", "produce Marketplace"],
        "actor_context": {"actor_kind": "city", "city_count": 3},
    }
    trace_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    report_path.write_text(json.dumps({
        "ok": True,
        "trace_path": str(trace_path),
        "turn_end": 40,
        "last": {"own_city_count": 4, "own_unit_count": 7, "wonder_count": 0},
        "per_turn": [{"turn": 32, "own_city_count": 4}],
    }), encoding="utf-8")

    report = filter_stage2_traces(Stage2TraceFilterConfig(
        inputs=(str(report_path),),
        glob_patterns=(),
        out=str(out_path),
    ))
    rows = [
        json.loads(line)
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert report["qualifying_reports"] == 1
    assert report["decisions"] == 1
    assert rows[0]["stage"] == "2"
    assert rows[0]["training_stage"] == "stage2"
    assert rows[0]["stage_reason"] == "fourth_city_or_better"
    assert rows[0]["stage_focus"] == "fourth_city_production"
    assert rows[0]["stage_progress"]["fourth_city_turn"] == 32
    assert report["focus_counts"] == {"fourth_city_production": 1}


def test_stage2_trace_filter_can_write_only_focused_rows(tmp_path):
    trace_path = tmp_path / "qualified.jsonl"
    report_path = tmp_path / "qualified.json"
    out_path = tmp_path / "stage2_focused.jsonl"
    focused = {
        **_record(role="engineer", source="tensor_policy"),
        "turn": 31,
        "action": {"ctrl_type": "unit", "actor_id": 9, "action_name": "build city"},
        "legal_actions": ["build city", "move North"],
        "actor_context": {"actor_kind": "unit", "unit_name": "Settlers", "city_count": 3},
    }
    generic = {
        **_record(role="science", source="llm"),
        "turn": 31,
        "action": {"ctrl_type": "tech", "actor_id": 0, "action_name": "research_tech_Pottery_1"},
        "legal_actions": ["research_tech_Pottery_1"],
    }
    trace_path.write_text(
        json.dumps(focused) + "\n" + json.dumps(generic) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(json.dumps({
        "ok": True,
        "trace_path": str(trace_path),
        "turn_end": 40,
        "last": {"own_city_count": 4, "own_unit_count": 7, "wonder_count": 0},
        "per_turn": [{"turn": 32, "own_city_count": 4}],
    }), encoding="utf-8")

    report = filter_stage2_traces(Stage2TraceFilterConfig(
        inputs=(str(report_path),),
        glob_patterns=(),
        out=str(out_path),
        focused_only=True,
    ))
    rows = [
        json.loads(line)
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert report["decisions"] == 1
    assert rows[0]["stage_focus"] == "fourth_city_settlement"


def test_behavior_clone_stage2_examples_are_weighted(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "trace.jsonl"
    stage1 = _record(role="governor")
    stage2 = {**_record(role="governor"), "stage": "2", "training_stage": "stage2"}
    path.write_text(
        "\n".join(json.dumps(record) for record in [stage1, stage2]) + "\n",
        encoding="utf-8",
    )

    report = train_behavior_clone_executor(
        [path],
        BehaviorCloneConfig(epochs=1, stage_weight=3.0),
        teacher_sources=["heuristic"],
        roles=["governor"],
    )

    assert report["stage_counts"] == {"2": 1, "unknown": 1}
    assert report["stage_weight"] == 3.0
    assert report["effective_example_weight_sum"] == 12.0


def test_behavior_clone_stage2_focused_examples_get_extra_weight(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "trace.jsonl"
    stage1 = _record(role="governor")
    focused_stage2 = {
        **_record(role="governor"),
        "stage": "2",
        "training_stage": "stage2",
        "stage_focus": "fourth_city_production",
    }
    path.write_text(
        "\n".join(json.dumps(record) for record in [stage1, focused_stage2]) + "\n",
        encoding="utf-8",
    )

    report = train_behavior_clone_executor(
        [path],
        BehaviorCloneConfig(epochs=1, stage_weight=3.0, stage_focus_weight=4.0),
        teacher_sources=["heuristic"],
        roles=["governor"],
    )

    assert report["stage_focus_counts"] == {
        "fourth_city_production": 1,
        "unknown": 1,
    }
    assert report["stage_focus_weight"] == 4.0
    assert report["effective_example_weight_sum"] == 39.0


def test_route_feature_variant_keeps_default_hash_compatible():
    base = {
        **_record(role="engineer"),
        "action": {
            "ctrl_type": "unit",
            "actor_id": 133,
            "action_name": "move NorthWest",
        },
        "legal_actions": ["move West", "move NorthWest"],
        "actor_context": {
            "actor_kind": "unit",
            "unit_name": "settlers",
            "unit_position": {"x": 5, "y": 37},
            "city_count": 2,
        },
    }
    shifted = {
        **base,
        "actor_context": {
            **base["actor_context"],
            "unit_position": {"x": 4, "y": 36},
        },
    }
    hash_idx = EXECUTOR_FEATURE_NAMES.index("action.hash01")
    default_a = executor_features_from_record(base)
    default_b = executor_features_from_record(shifted)
    route_a = executor_features_from_record(base, feature_variant="route_v2")
    route_b = executor_features_from_record(shifted, feature_variant="route_v2")

    assert len(route_a) == len(executor_feature_names("route_v2"))
    assert default_a[hash_idx] == default_b[hash_idx]
    assert route_a[hash_idx] != route_b[hash_idx]

    route_v3 = executor_features_from_record(base, feature_variant="route_v3")
    assert len(route_v3) == len(executor_feature_names("route_v3"))

    route_v4 = executor_features_from_record(base, feature_variant="route_v4")
    assert len(route_v4) == len(executor_feature_names("route_v4"))

    route_v5 = executor_features_from_record(base, feature_variant="route_v5")
    assert len(route_v5) == len(executor_feature_names("route_v5"))

    route_v6 = executor_features_from_record(base, feature_variant="route_v6")
    assert len(route_v6) == len(executor_feature_names("route_v6"))

    route_v7 = executor_features_from_record(base, feature_variant="route_v7")
    assert len(route_v7) == len(executor_feature_names("route_v7"))


def test_route_v4_features_mark_first_focus_wonders():
    record = {
        **_record(role="governor"),
        "goal": {
            "expansion": 0.3,
            "military": 0.1,
            "tech": 0.4,
            "diplomacy": 0.2,
            "build_focus": ["Pyramids", "Marketplace", "Library"],
        },
        "action": {
            "ctrl_type": "city",
            "actor_id": 121,
            "action_name": "produce Pyramids",
        },
        "legal_actions": ["produce Pyramids", "produce Marketplace"],
    }
    features = executor_features_from_record(record, feature_variant="route_v4")
    names = executor_feature_names("route_v4")

    assert features[names.index("action.focus.first_match")] == 1.0
    assert features[names.index("action.economy.is_wonder")] == 1.0
    assert features[names.index("action.economy.is_marketplace")] == 0.0


def test_route_v5_features_mark_city_micro_growth_incubation():
    record = {
        **_record(role="governor"),
        "goal": {
            "expansion": 0.52,
            "military": 0.15,
            "tech": 0.19,
            "diplomacy": 0.14,
            "build_focus": ["Settlers", "Workers", "Granary"],
        },
        "action": {
            "ctrl_type": "city",
            "actor_id": 125,
            "action_name": "city unwork 14 -2 1",
        },
        "legal_actions": [
            "city unwork 14 -2 1",
            "produce Warriors",
            "produce Coinage",
        ],
        "actor_context": {
            "actor_kind": "city",
            "city_count": 2,
            "size": 1,
            "current_production": "Warriors",
            "blocked_reasons": {"tile_micro": 1},
            "city_plan": {"focus": "growth_incubation"},
        },
    }
    features = executor_features_from_record(record, feature_variant="route_v5")
    names = executor_feature_names("route_v5")

    assert len(features) == len(names)
    assert features[names.index("action.city_micro.is_tile_micro")] == 1.0
    assert features[names.index("actor.city.size_one")] == 1.0
    assert features[names.index("actor.city.growth_incubation")] == 1.0
    assert features[names.index("actor.city.tile_micro_blocked")] == 1.0


def test_route_v6_features_mark_city_timing_without_city_micro():
    record = {
        **_record(role="governor"),
        "goal": {
            "expansion": 0.52,
            "military": 0.15,
            "tech": 0.19,
            "diplomacy": 0.14,
            "build_focus": ["Settlers", "Workers", "Granary"],
        },
        "action": {
            "ctrl_type": "city",
            "actor_id": 125,
            "action_name": "produce Settlers",
        },
        "legal_actions": [
            "produce Settlers",
            "produce Warriors",
            "produce Coinage",
        ],
        "actor_context": {
            "actor_kind": "city",
            "city_count": 2,
            "size": 1,
            "effective_production": "Settlers",
            "growth_blocked": True,
            "current_production_population_cost": True,
            "blocked_reasons": {"population_risk": 1},
            "city_plan": {"focus": "growth_incubation"},
        },
    }
    features = executor_features_from_record(record, feature_variant="route_v6")
    names = executor_feature_names("route_v6")

    assert len(features) == len(names)
    assert "action.city_micro.is_tile_micro" not in names
    assert "actor.city.tile_micro_blocked" not in names
    assert features[names.index("actor.city.pre_third_city")] == 1.0
    assert features[names.index("actor.city.size_one")] == 1.0
    assert features[names.index("actor.city.population_cost_blocked")] == 1.0
    assert features[names.index("actor.city.current_prod_settler_or_worker")] == 1.0
    assert features[names.index("action.production.is_settler_or_worker")] == 1.0


def test_route_v7_features_mark_pipeline_and_target_direction():
    record = {
        **_record(role="engineer"),
        "goal": {
            "expansion": 0.62,
            "military": 0.14,
            "tech": 0.14,
            "diplomacy": 0.10,
            "build_focus": ["Settlers", "Workers"],
        },
        "environment_frame": {
            "facts": {
                "cities": 4,
                "in_flight_settlers": 1,
                "settler_queue_count": 1,
                "target_city_floor": 5,
            },
            "tensor_directives": {"engineer": ["settle fourth city"]},
        },
        "action": {
            "ctrl_type": "unit",
            "actor_id": 156,
            "action_name": "move SouthWest",
        },
        "legal_actions": ["move West", "move SouthWest", "plant"],
        "actor_context": {
            "actor_kind": "unit",
            "unit_type": "Settlers",
            "unit_position": {"x": 8, "y": 18},
            "target_position": {"x": 6, "y": 21},
            "city_count": 4,
            "last_move": "move West",
            "in_flight_settlers": 1,
            "settler_queue_count": 1,
            "target_city_floor": 5,
        },
    }

    features = executor_features_from_record(record, feature_variant="route_v7")
    names = executor_feature_names("route_v7")

    assert len(features) == len(names)
    assert features[names.index("pipeline.in_flight_settlers_scaled")] > 0.0
    assert features[names.index("pipeline.settler_queue_count_scaled")] > 0.0
    assert features[names.index("pipeline.city_floor_remaining_scaled")] > 0.0
    assert features[names.index("route.target.known")] == 1.0
    assert features[names.index("route.target.action_toward")] == 1.0
    assert features[names.index("route.target.action_away")] == 0.0
    assert features[names.index("route.target.reverses_last_move")] == 0.0


def test_route_v7_features_detect_settler_backtracking():
    record = {
        **_record(role="engineer"),
        "action": {
            "ctrl_type": "unit",
            "actor_id": 144,
            "action_name": "move East",
        },
        "legal_actions": ["move East", "move West", "plant"],
        "actor_context": {
            "actor_kind": "unit",
            "unit_type": "Settlers",
            "unit_position": {"x": 12, "y": 20},
            "target_position": {"x": 9, "y": 20},
            "city_count": 3,
            "last_move": "move West",
            "in_flight_settlers": 1,
            "target_city_floor": 5,
        },
    }

    features = executor_features_from_record(record, feature_variant="route_v7")
    names = executor_feature_names("route_v7")

    assert features[names.index("route.target.action_toward")] == 0.0
    assert features[names.index("route.target.action_away")] == 1.0
    assert features[names.index("route.target.reverses_last_move")] == 1.0


def test_live_unit_route_context_supplies_pipeline_metadata_without_guessing_target():
    bb = TeamBlackboard()
    bb.goals = GoalVector(
        expansion_weight=0.50,
        military_weight=0.15,
        tech_weight=0.20,
        diplomacy_weight=0.15,
        build_focus=["Settlers", "Workers"],
    )
    bb.environment_frame = {
        "facts": {"cities": 4, "target_city_floor": 4, "gold": 60},
    }
    bb.interaction_trace = [
        {
            "turn": 34,
            "action": {
                "ctrl_type": "unit",
                "actor_id": 156,
                "action_name": "move West",
            },
            "actor_context": {"unit_position": {"x": 9, "y": 20}},
        }
    ]
    status = [[2 for _ in range(28)] for _ in range(28)]
    terrain = [[1 for _ in range(28)] for _ in range(28)]
    city_owner = [[255 for _ in range(28)] for _ in range(28)]
    output = [[[2, 1, 1] for _ in range(28)] for _ in range(28)]
    observation = {
        "unit": {
            156: {"owner": 0, "x": 10, "y": 20},
            170: {"owner": 0, "x": 12, "y": 20},
        },
        "city": {
            121: {"owner": 0, "x": 7, "y": 18, "size": 2},
            125: {"owner": 0, "x": 13, "y": 22, "size": 2},
        },
        "map": {
            "status": status,
            "terrain": terrain,
            "city_owner": city_owner,
            "output": output,
        },
    }
    info = {
        "turn": 35,
        "my_player_id": 0,
        "llm_info": {
            "unit": {
                156: {"name": "Settlers 156"},
                170: {"name": "Settlers 170"},
            },
            "city": {
                121: {"observations": {"producing": "Settlers"}},
                125: {"observations": {"producing": "Warriors"}},
            },
        },
    }
    ctx = RoleContext(observation, info, bb, set())

    context = unit_route_context(
        ctx,
        156,
        ["move East", "move SouthWest", "plant"],
        unit_name="settlers",
    )

    assert context["last_move"] == "move west"
    assert context["in_flight_settlers"] == 2
    assert context["settler_queue_count"] == 1
    assert context["target_city_floor"] == 5
    assert context["at_target_site"] is False
    assert "target_position" not in context
    assert "target_source" not in context


def test_live_unit_route_context_can_enable_estimated_target(monkeypatch):
    monkeypatch.setenv("CIVTEAM_ENABLE_ESTIMATED_SETTLER_TARGET", "1")
    bb = TeamBlackboard()
    bb.goals = GoalVector(
        expansion_weight=0.50,
        military_weight=0.15,
        tech_weight=0.20,
        diplomacy_weight=0.15,
        build_focus=["Settlers", "Workers"],
    )
    bb.environment_frame = {
        "facts": {"cities": 4, "target_city_floor": 4, "gold": 60},
    }
    status = [[2 for _ in range(28)] for _ in range(28)]
    terrain = [[1 for _ in range(28)] for _ in range(28)]
    city_owner = [[255 for _ in range(28)] for _ in range(28)]
    output = [[[2, 1, 1] for _ in range(28)] for _ in range(28)]
    observation = {
        "unit": {156: {"owner": 0, "x": 10, "y": 20}},
        "city": {
            121: {"owner": 0, "x": 7, "y": 18, "size": 2},
            125: {"owner": 0, "x": 13, "y": 22, "size": 2},
        },
        "map": {
            "status": status,
            "terrain": terrain,
            "city_owner": city_owner,
            "output": output,
        },
    }
    info = {
        "turn": 35,
        "my_player_id": 0,
        "llm_info": {"unit": {156: {"name": "Settlers 156"}}},
    }
    ctx = RoleContext(observation, info, bb, set())

    context = unit_route_context(
        ctx,
        156,
        ["move East", "move SouthWest", "plant"],
        unit_name="settlers",
    )

    assert context["target_source"] == "estimated_frontier"
    assert context["target_position"] != context["unit_position"]


def test_live_unit_actor_context_marks_found_city_as_target_site():
    bb = TeamBlackboard()
    bb.goals = GoalVector(
        expansion_weight=0.50,
        military_weight=0.15,
        tech_weight=0.20,
        diplomacy_weight=0.15,
        build_focus=["Settlers"],
    )
    bb.environment_frame = {
        "facts": {"cities": 4, "target_city_floor": 5, "gold": 30},
    }
    observation = {
        "unit": {156: {"owner": 0, "x": 14, "y": 21}},
        "city": {121: {"owner": 0, "x": 10, "y": 20, "size": 2}},
    }
    info = {
        "turn": 37,
        "my_player_id": 0,
        "llm_info": {"unit": {156: {"name": "Settlers 156"}}},
    }
    ctx = RoleContext(observation, info, bb, set())

    context = _unit_actor_context(ctx, 156, ["build city", "move West"])

    assert context["unit_position"] == {"x": 14, "y": 21}
    assert context["target_position"] == {"x": 14, "y": 21}
    assert context["target_source"] == "legal_found_city"
    assert context["at_target_site"] is True


def test_executor_features_mark_blocked_city_micro_as_wasteful():
    record = {
        **_record(role="governor"),
        "action": {
            "ctrl_type": "city",
            "actor_id": 125,
            "action_name": "city unwork 14 -2 1",
        },
        "legal_actions": [
            "city unwork 14 -2 1",
            "produce Warriors",
            "produce Coinage",
        ],
        "actor_context": {
            "actor_kind": "city",
            "city_count": 2,
            "size": 1,
            "blocked_reasons": {"tile_micro": 1, "population_risk": 1},
            "city_plan": {"focus": "growth_incubation"},
        },
        "environment_frame": {
            "tensor_directives": {"governor": ["avoid tile micro", "low commitment"]},
        },
    }

    features = executor_features_from_record(record, feature_variant="route_v7")
    names = executor_feature_names("route_v7")

    assert features[names.index("action.matches_tensor_directive")] == 0.0
    assert features[names.index("action.is_potentially_wasteful")] == 1.0


def test_behavior_clone_does_not_relabel_city_micro_without_explicit_permission():
    record = {
        **_record(role="governor"),
        "fronts": {"max_threat": 0.0},
        "strategic_flags": {"need_defense": False, "need_diplomacy": False},
        "goal": {
            "expansion": 0.52,
            "military": 0.15,
            "tech": 0.19,
            "diplomacy": 0.14,
            "build_focus": ["Settlers", "Workers", "Granary"],
        },
        "action": {
            "ctrl_type": "city",
            "actor_id": 125,
            "action_name": "produce Warriors",
        },
        "legal_actions": [
            "city unwork 14 -2 1",
            "produce Warriors",
            "produce Barracks",
            "produce Coinage",
        ],
        "actor_context": {
            "actor_kind": "city",
            "city_count": 2,
            "size": 1,
            "current_production": "Warriors",
            "blocked_reasons": {"tile_micro": 1, "growth_incubation_low_value": 2},
            "city_plan": {"focus": "growth_incubation"},
        },
    }

    examples = build_behavior_clone_examples(
        [record],
        teacher_sources=["heuristic"],
        objective_id="fourth_city_first_wonder",
        objective_relabel_margin=0.1,
        feature_variant="route_v6",
    )

    assert len(examples) == 1
    assert examples[0].legal_actions[examples[0].target_index] == "produce Warriors"
    assert examples[0].target_origin == "teacher"


def test_behavior_clone_can_relabel_tile_micro_when_explicitly_allowed():
    record = {
        **_record(role="governor"),
        "fronts": {"max_threat": 0.0},
        "strategic_flags": {"need_defense": False, "need_diplomacy": False},
        "goal": {
            "expansion": 0.52,
            "military": 0.15,
            "tech": 0.19,
            "diplomacy": 0.14,
            "build_focus": ["Settlers", "Workers", "Granary"],
        },
        "action": {
            "ctrl_type": "city",
            "actor_id": 125,
            "action_name": "produce Warriors",
        },
        "legal_actions": [
            "city unwork 14 -2 1",
            "produce Warriors",
            "produce Barracks",
            "produce Coinage",
        ],
        "actor_context": {
            "actor_kind": "city",
            "city_count": 2,
            "size": 1,
            "current_production": "Warriors",
            "blocked_reasons": {"tile_micro": 1, "growth_incubation_low_value": 2},
            "city_plan": {"focus": "growth_incubation"},
        },
    }

    examples = build_behavior_clone_examples(
        [record],
        teacher_sources=["heuristic"],
        objective_id="fourth_city_first_wonder",
        objective_relabel_margin=0.1,
        feature_variant="route_v5",
        allow_city_micro_objective=True,
    )

    assert len(examples) == 1
    assert examples[0].legal_actions[examples[0].target_index] == "city unwork 14 -2 1"
    assert examples[0].target_origin == "objective:fourth_city_first_wonder"


def test_fourth_city_objective_prefers_wonder_over_generic_economy_after_floor():
    record = {
        **_record(role="governor"),
        "fronts": {"max_threat": 0.0},
        "strategic_flags": {"need_defense": False},
        "goal": {
            "expansion": 0.38,
            "military": 0.12,
            "tech": 0.35,
            "diplomacy": 0.15,
        },
        "action": {
            "ctrl_type": "city",
            "actor_id": 125,
            "action_name": "produce Marketplace",
        },
        "legal_actions": [
            "produce Marketplace",
            "produce Pyramids",
            "produce Library",
        ],
        "actor_context": {
            "actor_kind": "city",
            "city_count": 4,
            "size": 3,
            "city_plan": {"focus": "first_wonder"},
        },
    }

    examples = build_behavior_clone_examples(
        [record],
        teacher_sources=["heuristic"],
        objective_id="fourth_city_first_wonder",
        objective_relabel_margin=0.05,
        feature_variant="route_v7",
    )

    assert len(examples) == 1
    assert examples[0].legal_actions[examples[0].target_index] == "produce Pyramids"
    assert examples[0].target_origin == "objective:fourth_city_first_wonder"


def test_fourth_city_objective_prefers_settler_moves_toward_target():
    record = {
        **_record(role="engineer"),
        "fronts": {"max_threat": 0.0},
        "strategic_flags": {"need_defense": False},
        "goal": {
            "expansion": 0.62,
            "military": 0.08,
            "tech": 0.18,
            "diplomacy": 0.12,
        },
        "action": {
            "ctrl_type": "unit",
            "actor_id": 156,
            "action_name": "move East",
        },
        "legal_actions": ["move East", "move West", "move North"],
        "actor_context": {
            "actor_kind": "unit",
            "unit_name": "Settlers",
            "city_count": 3,
            "unit_position": {"x": 8, "y": 20},
            "target_position": {"x": 6, "y": 20},
            "last_move": "move West",
            "target_city_floor": 4,
        },
    }

    examples = build_behavior_clone_examples(
        [record],
        teacher_sources=["heuristic"],
        objective_id="fourth_city_first_wonder",
        objective_relabel_margin=0.05,
        feature_variant="route_v7",
    )

    assert len(examples) == 1
    assert examples[0].legal_actions[examples[0].target_index] == "move West"
    assert examples[0].target_origin == "objective:fourth_city_first_wonder"


def test_executor_features_mark_settler_keep_activity_as_stalling():
    record = {
        **_record(role="engineer"),
        "goal": {
            "expansion": 0.7,
            "military": 0.1,
            "tech": 0.1,
            "diplomacy": 0.1,
        },
        "action": {
            "ctrl_type": "unit",
            "actor_id": 133,
            "action_name": "keep activity",
        },
        "legal_actions": ["keep activity", "move NorthWest"],
        "actor_context": {
            "actor_kind": "unit",
            "unit_name": "settlers",
        },
    }
    features = executor_features_from_record(record)

    assert features[EXECUTOR_FEATURE_NAMES.index("action.is_idle_or_wait")] == 1.0
    assert features[EXECUTOR_FEATURE_NAMES.index("action.is_potentially_wasteful")] == 1.0


def test_behavior_clone_reports_arena_prior_usage(tmp_path):
    pytest.importorskip("torch")
    trace_path = tmp_path / "trace.jsonl"
    prior_path = tmp_path / "arena.json"
    record = {
        **_record(),
        "action": {
            "ctrl_type": "city",
            "actor_id": 11,
            "action_name": "produce Barracks",
        },
        "legal_actions": ["produce Barracks", "produce Settlers"],
    }
    trace_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    prior_path.write_text(json.dumps({
        "roles": {
            "governor": {
                "objective_id": "peaceful_expansion",
                "quest_reward_delta": 8.0,
                "learned_action_counts": {"build_settler": 12},
            }
        }
    }), encoding="utf-8")

    report = train_behavior_clone_executor(
        [trace_path],
        BehaviorCloneConfig(
            epochs=1,
            arena_prior_paths=(str(prior_path),),
            arena_prior_weight=1.0,
        ),
        teacher_sources=["heuristic"],
    )

    assert report["arena_prior_roles"] == ["governor"]
    assert report["target_origin_counts"] == {"arena_prior": 1}


def test_role_command_policy_adapter_passes_live_blackboard_command():
    captured = {}

    class FakePolicy:
        def act(self, command, role, ctrl_type, actor_id, legal):
            captured.update({
                "turn": command.turn,
                "goal": command.goal,
                "fronts": command.fronts,
                "role": role,
                "ctrl_type": ctrl_type,
                "actor_id": actor_id,
            })
            return legal[-1], 0.8

    bb = TeamBlackboard()
    bb.goals = GoalVector(expansion_weight=0.8)
    bb.fronts = {"max_threat": 0.2}
    ctx = RoleContext(
        observation={},
        info={"turn": 7},
        blackboard=bb,
        already_planned_actors=set(),
    )

    action, score = RoleCommandPolicyAdapter(FakePolicy(), "engineer").act_unit(
        ctx, 42, ["move North", "build road"],
    )

    assert action == "build road"
    assert score == 0.8
    assert captured["turn"] == 7
    assert captured["goal"]["expansion"] == 0.8
    assert captured["fronts"] == {"max_threat": 0.2}
    assert captured["role"] == "engineer"
    assert captured["ctrl_type"] == "unit"
    assert captured["actor_id"] == 42


def test_role_command_policy_adapter_passes_actor_context_to_executor():
    captured = {}

    class FakePolicy:
        def act(self, command, role, ctrl_type, actor_id, legal, actor_context=None):
            captured.update({
                "command": command,
                "role": role,
                "ctrl_type": ctrl_type,
                "actor_id": actor_id,
                "actor_context": actor_context,
            })
            return legal[0], 0.7

    bb = TeamBlackboard()
    bb.goals = GoalVector(expansion_weight=0.9)
    bb.environment_frame = {
        "facts": {"cities": 2},
        "pressures": {"expansion": 0.8},
        "affordances": {"can_found_city": True},
        "tensor_directives": {"engineer": ["settle frontier when legal"]},
    }
    ctx = RoleContext(
        observation={
            "unit": {
                42: {
                    "type_name": "Settlers",
                    "moves_left": 3,
                    "x": 12,
                    "y": 9,
                },
            },
        },
        info={"turn": 8},
        blackboard=bb,
        already_planned_actors=set(),
    )

    action, score = RoleCommandPolicyAdapter(FakePolicy(), "engineer").act_unit(
        ctx, 42, ["build city", "move North"],
    )

    assert action == "build city"
    assert score == 0.7
    assert captured["command"].goal["expansion"] == 0.9
    assert captured["command"].environment_frame["affordances"]["can_found_city"] is True
    assert captured["actor_context"]["actor_kind"] == "unit"
    assert captured["actor_context"]["unit_name"] == "settlers"
    assert captured["actor_context"]["unit_type"] == "settlers"
    assert captured["actor_context"]["city_count"] == 2
    assert captured["actor_context"]["moves_left"] == 3
    assert captured["actor_context"]["x"] == 12
    assert captured["actor_context"]["y"] == 9


def test_role_command_policy_adapter_passes_city_local_context_to_executor():
    captured = {}

    class FakePolicy:
        def act(self, command, role, ctrl_type, actor_id, legal, actor_context=None):
            captured["actor_context"] = actor_context
            return legal[0], 0.7

    ctx = RoleContext(
        observation={
            "city": {
                121: {
                    "name": "Ada",
                    "size": 2,
                    "surplus_food": 1,
                    "surplus_shield": 2,
                    "turns_to_prod_complete": 4,
                },
            },
        },
        info={
            "turn": 8,
            "llm_info": {
                "city": {
                    121: {
                        "observations": {"producing": "Settlers"},
                    },
                },
            },
        },
        blackboard=TeamBlackboard(),
        already_planned_actors=set(),
    )

    action, _score = RoleCommandPolicyAdapter(FakePolicy(), "governor").act_city(
        ctx, 121, ["produce Settlers"],
    )

    assert action == "produce Settlers"
    assert captured["actor_context"]["actor_kind"] == "city"
    assert captured["actor_context"]["size"] == 2
    assert captured["actor_context"]["current_production"] == "Settlers"
