from civrealm.civ_team.train.arena_executor import (
    ArenaExecutorTrainConfig,
    TabularArenaExecutorPolicy,
    action_key,
    evaluate_arena_executor_in_civ,
    state_key,
    train_arena_executor,
)


def test_arena_executor_training_learns_peaceful_engineer_settlement():
    cfg = ArenaExecutorTrainConfig(
        role="engineer",
        scenario_id="settler_race",
        objective_id="peaceful_expansion",
        episodes=12,
        max_turns=6,
        epsilon=0.20,
        seed=3,
    )

    report = train_arena_executor(cfg)

    assert report["ok"] is True
    assert report["evaluation"]["mean_return"] > 0.0
    assert report["evaluation"]["action_counts"]["settle_city"] > 0
    assert report["full_civ_evaluation"]["episodes"] > 0
    assert "quest_reward_delta" in report["full_civ_evaluation"]
    assert report["policy"]["q_rows"]


def test_tabular_arena_executor_policy_round_trips_and_evaluates_in_full_civ():
    cfg = ArenaExecutorTrainConfig(
        role="engineer",
        scenario_id="settler_race",
        objective_id="peaceful_expansion",
        episodes=8,
        max_turns=6,
        epsilon=0.20,
        seed=4,
    )
    report = train_arena_executor(cfg)
    policy = TabularArenaExecutorPolicy.from_dict(report["policy"])

    evaluation = evaluate_arena_executor_in_civ(policy, cfg, episodes=2)

    assert evaluation["episodes"] == 2
    assert evaluation["learned_action_counts"]
    assert evaluation["baseline_action_counts"]
    assert isinstance(evaluation["quest_reward_delta"], float)


def test_arena_executor_training_learns_active_military_under_war_doctrine():
    cfg = ArenaExecutorTrainConfig(
        role="military",
        scenario_id="border_war",
        objective_id="conquest_expansion",
        teammate_style="military",
        opponent_style="balanced",
        episodes=12,
        max_turns=6,
        epsilon=0.20,
        seed=9,
    )

    report = train_arena_executor(cfg)

    assert report["ok"] is True
    assert report["evaluation"]["mean_return"] > 0.0
    assert any(
        action in report["evaluation"]["action_counts"]
        for action in ("attack", "raid")
    )


def test_state_and_action_keys_are_stable_for_executor_tables():
    obs = {
        "turn": 0,
        "self": {"cities": 1, "settlers": 2, "military": 0.8},
        "opponents": {1: {"cities": 1, "military": 0.8}},
    }
    action = {"kind": "settle_city", "value": None}

    assert state_key(obs, "peaceful_expansion") == (
        "peaceful_expansion", "0", 1, 2, 0, 0,
    )
    assert action_key(action) == ("settle_city", "None")
