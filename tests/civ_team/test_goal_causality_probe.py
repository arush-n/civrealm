from civrealm.civ_team.validation.goal_causality_probe import (
    run_goal_causality_probe,
)


def test_goal_causality_probe_proves_goals_change_tensor_routing():
    report = run_goal_causality_probe()
    results = {row.name: row for row in report.results}

    assert report.ok
    assert results["expansion"].task_agents != results["military"].task_agents
    assert "settlement_executor" in results["expansion"].task_agents
    assert "field_defense_executor" in results["military"].task_agents
    assert "city_economy_executor" in results["science"].task_agents
