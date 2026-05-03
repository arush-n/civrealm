from civrealm.civ_team import CivTeam


def test_current_turn_advisors_ground_tensor_task_board_and_action_trace():
    team = CivTeam(civ_id=0)
    observation = {
        "player": {0: {"player_id": 0, "government_name": "Despotism", "gold": 40}},
        "city": {11: {"owner": 0, "size": 2}},
        "unit": {},
        "others_player": {
            1: {
                "player_id": 1,
                "score": 30,
                "government_name": "Despotism",
                "researching": "Bronze Working",
                "love": -5,
            }
        },
        "others_unit": {91: {"owner": 1, "type_name": "Warriors"}},
        "others_city": {31: {"owner": 1, "size": 1}},
        "map": {"status": [[0, 1], [2, 2]]},
    }
    info = {
        "turn": 12,
        "my_player_id": 0,
        "available_actions": {
            "city": {
                11: {
                    "produce Settlers": True,
                    "produce Granary": True,
                }
            }
        },
    }

    action = team.act(observation, info)
    snapshot = team.snapshot()

    assert action == ("city", 11, "produce Settlers")
    assert snapshot["metrics"]["government.plan.refreshed_after_advisors"] == 1.0
    assert snapshot["subagent_reports"]["cartographer_logistics"]["report"]["priority"]
    assert snapshot["subagent_reports"]["city_health_monitor"]["report"]["status"] in {"healthy", "watch", "critical"}
    assert snapshot["subagent_reports"]["territory_manager"]["report"]["posture"]
    assert snapshot["subagent_reports"]["intelligence_director"]["report"]["beliefs"]
    assert snapshot["subagent_reports"]["verification_auditor"]["report"]["status"] in {"pass", "warn"}
    assert snapshot["subagent_reports"]["mcts_rollout_planner"]["report"]["best_action"]

    tasks = snapshot["tensor_task_board"]["tasks"]
    assert tasks
    assert any(
        task["evidence"].get("logistics_priority")
        for task in tasks
    )
    assert any(
        task["evidence"].get("territory_posture")
        for task in tasks
    )
    assert any(
        task["evidence"].get("rollout_best_action")
        for task in tasks
    )
    assert any(
        task["evidence"].get("opponent_primary_rival") is not None
        for task in tasks
    )

    trace = snapshot["trace"][-1]
    assert trace["logistics_plan"]["priority"]
    assert trace["city_health_plan"]["status"] in {"healthy", "watch", "critical"}
    assert trace["territory_plan"]["posture"]
    assert trace["rollout_plan"]["best_action"]
    assert trace["opponent_beliefs"]["beliefs"]
    assert trace["verification_audit"]["status"] in {"pass", "warn"}


def test_government_growth_pressure_routes_city_action_over_recon_move():
    team = CivTeam(civ_id=0)
    observation = {
        "player": {0: {"player_id": 0, "government_name": "Despotism", "gold": 40}},
        "city": {11: {"owner": 0, "size": 2}},
        "unit": {41: {"owner": 0, "type_name": "Scout"}},
        "others_player": {},
        "others_unit": {},
        "others_city": {},
        "map": {"status": [[0, 1], [2, 2]]},
    }
    info = {
        "turn": 12,
        "my_player_id": 0,
        "llm_info": {"unit": {41: {"name": "Scout 41"}}},
        "available_actions": {
            "city": {
                11: {
                    "produce Settlers": True,
                    "produce Granary": True,
                }
            },
            "unit": {
                41: {
                    "move West": True,
                    "move East": True,
                }
            },
        },
    }

    action = team.act(observation, info)
    snapshot = team.snapshot()
    trace = snapshot["trace"][-1]

    assert action[0] == "city"
    assert trace["role"] == "governor"
    assert trace["proposal_count"] >= 2
    assert trace["fusion"]["coordination"] > 0
    assert (
        trace["fusion"]["tags"]["coordination_mode"]
        == "governor_city_output"
    )
