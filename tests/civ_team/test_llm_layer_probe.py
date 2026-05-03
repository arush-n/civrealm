from civrealm.civ_team.validation.llm_layer_probe import (
    LLMProbeScenario,
    compact_probe_report,
    run_llm_layer_probe,
)


def test_llm_layer_probe_captures_prompt_outputs_and_grounded_goals():
    report = run_llm_layer_probe()

    scenarios = {row.scenario: row for row in report.results}
    expansion = scenarios["early_expansion_vs_diplomacy_drift"]
    defense = scenarios["visible_threat_requires_defense"]

    assert expansion.raw_response["diplomacy"] > expansion.raw_response["expansion"]
    assert expansion.effective_goal["expansion"] > expansion.effective_goal["diplomacy"]
    assert defense.effective_goal["military"] > defense.effective_goal["expansion"]
    assert expansion.llm_outputs
    assert expansion.llm_outputs[-1]["payload"]["post_grounding"] is True
    assert defense.llm_outputs[-1]["payload"]["post_council"] is True


def test_llm_layer_probe_checks_context_and_tensor_pressure():
    report = run_llm_layer_probe()

    for result in report.results:
        assert all(result.prompt_checks.values())
        assert result.selected_subagents
        assert result.prompt_excerpt

    expansion = next(row for row in report.results if row.expected_domain == "expansion")
    defense = next(row for row in report.results if row.expected_domain == "military")

    assert {"settlement_executor", "city_growth_executor"}.intersection(
        expansion.task_agents
    )
    assert {"field_defense_executor", "city_defense_executor"}.intersection(
        defense.task_agents
    )
    assert not any(
        finding.startswith("prompt_missing") or finding.startswith("final_goal_not")
        for finding in report.findings
    )
    assert any("raw_expansion_underweighted_but_grounded" in finding for finding in report.findings)


def test_llm_layer_probe_flags_raw_thought_quality_without_blocking_grounding():
    scenario = LLMProbeScenario(
        name="raw_quality_regression",
        expected_domain="expansion",
        raw_response={
            "expansion": 0,
            "military": 0,
            "tech": 0,
            "diplomacy": 0,
            "primary_rival": 9,
            "stance": {"9": "cooperative"},
            "tech_focus": ["settlement_planner"],
            "build_focus": ["city_growth_executor"],
            "notes": "No expansion is needed despite settlement pressure on the frontier.",
        },
        observation={
            "city": {11: {"owner": 0, "size": 2}},
            "unit": {101: {"owner": 0, "type_rule_name": "Settlers"}},
        },
        info={
            "turn": 2,
            "my_player_id": 0,
            "available_actions": {
                "unit": {101: {"build city": True}},
                "city": {11: {"produce Settlers": True}},
            },
        },
    )

    report = run_llm_layer_probe([scenario])
    result = report.results[0]

    assert report.ok
    assert "raw_zero_goal_weights" in result.tuning_findings
    assert "raw_invented_stance_players:9" in result.tuning_findings
    assert "raw_invented_primary_rival:9" in result.tuning_findings
    assert any(
        finding.startswith("raw_focus_contains_agent_names")
        for finding in result.tuning_findings
    )
    assert "raw_notes_contradict_goal_weights" in result.tuning_findings


def test_llm_layer_probe_compact_report_removes_bulk_metrics():
    report = run_llm_layer_probe()
    compact = compact_probe_report(report)

    assert compact["kind"].endswith(".compact")
    assert "metrics" not in compact["results"][0]
    assert compact["results"][0]["raw_response"]
