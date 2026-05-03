from civrealm.civ_team.validation.persona_divergence import (
    PersonaDivergenceConfig,
    run_persona_divergence,
)


def test_persona_divergence_report_shows_different_opening_preferences():
    report = run_persona_divergence(PersonaDivergenceConfig(
        personas=("frontier_scribe", "merchant_senate"),
        scenario_id="balanced_duel",
        objective_id="peaceful_expansion",
        opponent_style="balanced",
        episodes=3,
        turns=6,
        use_llm_memory=False,
    ))

    assert report["ok"] is True
    assert report["divergence"]["distinct_first_styles"] >= 2
    assert report["personas"]["frontier_scribe"]["chosen_styles"][0] == "expansion"
    assert report["personas"]["merchant_senate"]["chosen_styles"][0] == "diplomacy"
