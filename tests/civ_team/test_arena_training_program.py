from civrealm.civ_team.train.arena_training_program import (
    ArenaProgramPlan,
    ArenaTrainingProgramConfig,
    run_arena_training_program,
)


def test_arena_training_program_trains_multiple_roles_under_objectives():
    report = run_arena_training_program(ArenaTrainingProgramConfig(
        plans=(
            ArenaProgramPlan("engineer", "settler_race", "peaceful_expansion"),
            ArenaProgramPlan("governor", "settler_race", "peaceful_expansion"),
            ArenaProgramPlan("military", "border_war", "conquest_expansion",
                             teammate_style="military",
                             opponent_style="balanced"),
        ),
        episodes=8,
        max_turns=6,
        epsilon=0.15,
        seed=5,
    ))

    assert report["ok"] is True
    assert set(report["roles"]) == {"engineer", "governor", "military"}
    assert report["ranking"]
    for role, result in report["roles"].items():
        assert result["policy"]["q_rows"]
        assert result["evaluation"]["episodes"] > 0
    military = report["roles"]["military"]
    assert military["evaluation"]["mean_return"] > 0.0
    assert any(
        action in military["evaluation"]["action_counts"]
        for action in ("attack", "raid")
    )
    military_summary = next(row for row in report["summary"] if row["role"] == "military")
    assert military_summary["best_action"] in {"attack", "raid"}
    assert military_summary["dominant_eval_action"]
