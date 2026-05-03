from civrealm.civ_team.validation.arena_population import (
    ArenaLeagueConfig,
    run_arena_population_league,
)


def test_arena_population_league_ranks_by_quest_reward_not_raw_score():
    report = run_arena_population_league(ArenaLeagueConfig(
        scenario_id="settler_race",
        objective_id="peaceful_expansion",
        styles=("expansion", "military"),
        opponent_styles=("balanced",),
        turns=10,
    ))

    standings = report["standings"]
    assert report["ok"] is True
    assert report["ranking"][0] == "expansion"
    assert standings["expansion"]["mean_quest_reward"] > standings["military"]["mean_quest_reward"]
    assert standings["military"]["mean_raw_score_delta"] > standings["expansion"]["mean_raw_score_delta"]
