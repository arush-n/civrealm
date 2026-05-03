import json
from types import SimpleNamespace

from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.coordinator import Coordinator
from civrealm.civ_team.roles.advisors import CityHealthMonitorAdvisor
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.roles.executors.city_safety import city_actor_context
from civrealm.civ_team.roles.executors.city_selection import governor_action_task_fit
from civrealm.civ_team.strategy.task_board import build_tensor_task_board
from civrealm.civ_team.train.stage2_settler_latency import (
    analyze_stage2_settler_latency,
)
from civrealm.civ_team.validation.queued_settler_replay_probe import (
    _queued_settler_city_records,
    _task_fit_winner,
)


def _row(report, turn, ctrl, actor_id, action_name, actor_context=None, **extra):
    payload = {
        "type": "action",
        "turn": turn,
        "stage_source_report": str(report),
        "stage_source_trace": str(report).replace(".json", ".jsonl"),
        "action": {
            "ctrl_type": ctrl,
            "actor_id": actor_id,
            "action_name": action_name,
        },
        "actor_context": actor_context or {},
    }
    payload.update(extra)
    return payload


def test_stage2_settler_latency_diagnoses_slow_city3_queue(tmp_path):
    report = tmp_path / "stage2_run.json"
    report.write_text(
        json.dumps(
            {
                "per_turn": [
                    {"turn": 15, "own_city_count": 2},
                    {"turn": 16, "own_city_count": 3},
                    {"turn": 34, "own_city_count": 4},
                ],
                "last": {"own_city_count": 4},
            }
        ),
        encoding="utf-8",
    )
    dataset = tmp_path / "stage2_dataset.jsonl"
    rows = [
        _row(
            report,
            14,
            "unit",
            10,
            "move North",
            {"unit_name": "Settlers", "city_count": 2, "target_city_floor": 4},
        ),
        _row(
            report,
            16,
            "unit",
            10,
            "build city",
            {"unit_name": "Settlers", "city_count": 2, "target_city_floor": 4},
        ),
        _row(
            report,
            16,
            "city",
            135,
            "produce Settlers",
            {"city_id": 135, "city_count": 3, "target_city_floor": 4, "size": 1},
            city_health_plan={
                "city_reports": [
                    {"city_id": "135", "food_surplus": 0.0},
                ],
            },
        ),
        _row(
            report,
            31,
            "unit",
            150,
            "move West",
            {"unit_name": "Settlers", "city_count": 3, "target_city_floor": 4},
        ),
        _row(
            report,
            34,
            "unit",
            150,
            "build city",
            {"unit_name": "Settlers", "city_count": 3, "target_city_floor": 4},
        ),
    ]
    dataset.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    analysis = analyze_stage2_settler_latency(dataset)

    assert analysis["run_count"] == 1
    assert analysis["summary"]["mean_queue_to_complete_turns"] == 15.0
    run = analysis["runs"][0]
    assert run["third_city_turn"] == 16
    assert run["fourth_city_turn"] == 34
    assert run["city3_size_at_queue"] == 1.0
    assert run["city3_food_surplus_at_queue"] == 0.0
    assert run["queue_to_complete_turns"] == 15
    assert run["queue_to_fourth_city_turns"] == 18
    assert run["diagnosis"] == "queue_to_complete_gt_12_turns_production_or_growth_latency"


def test_blackboard_records_stage2_settler_queue_and_completion_metrics():
    bb = TeamBlackboard()
    bb.turn = 16
    bb.record_interaction(
        role_name="governor",
        ctrl_type="city",
        actor_id=135,
        action_name="produce Settlers",
        source="tensor_policy",
        score=0.9,
        urgency=0.1,
        proposal_count=1,
        legal_actions=["produce Settlers"],
        proposal_extra={
            "actor_context": {
                "city_id": 135,
                "city_count": 3,
                "target_city_floor": 4,
                "size": 1,
            }
        },
    )
    bb.turn = 29
    bb.record_interaction(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=150,
        action_name="move West",
        source="tensor_policy",
        score=0.9,
        urgency=0.1,
        proposal_count=1,
        legal_actions=["move West"],
        proposal_extra={"actor_context": {"unit_name": "Settlers"}},
    )

    assert bb.metrics["stage2.city3.size_at_queue"] == 1.0
    assert bb.metrics["stage2.settler.queue_turn"] == 16.0
    assert bb.metrics["stage2.settler.queue_to_complete_turns"] == 13.0
    assert bb.metrics["stage2.settler.queue_observed"] == 1.0
    assert bb.metrics["stage2.settler.completion_observed"] == 1.0


def test_blackboard_tracks_same_turn_third_city_queue():
    bb = TeamBlackboard()
    bb.turn = 16
    bb.record_interaction(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=132,
        action_name="build city",
        source="tensor_policy",
        score=0.9,
        urgency=0.1,
        proposal_count=1,
        legal_actions=["build city"],
        proposal_extra={
            "actor_context": {
                "unit_name": "Settlers",
                "city_count": 2,
                "target_city_floor": 4,
            }
        },
    )

    record = bb.record_interaction(
        role_name="governor",
        ctrl_type="city",
        actor_id=136,
        action_name="produce Settlers",
        source="tensor_policy",
        score=0.9,
        urgency=0.1,
        proposal_count=1,
        legal_actions=["produce Settlers"],
        proposal_extra={
            "actor_context": {
                "city_id": 136,
                "city_count": 2,
                "target_city_floor": 4,
                "size": 1,
            }
        },
    )

    assert bb.metrics["stage2.settler.queue_turn"] == 16.0
    assert bb.metrics["stage2.city3.size_at_queue"] == 1.0
    assert record["stage2_settler_timing"]["third_city_turn"] == 16
    assert record["stage2_settler_timing"]["queue_city_id"] == "136"
    assert record["stage2_metrics"]["stage2.settler.queue_observed"] == 1.0


def test_blackboard_records_slow_stage2_settler_queue_pressure():
    bb = TeamBlackboard()
    bb.turn = 16
    bb.record_interaction(
        role_name="governor",
        ctrl_type="city",
        actor_id=143,
        action_name="produce Settlers",
        source="tensor_policy",
        score=0.9,
        urgency=0.1,
        proposal_count=1,
        legal_actions=["produce Settlers"],
        proposal_extra={
            "actor_context": {
                "city_id": 143,
                "city_count": 3,
                "target_city_floor": 4,
                "size": 1,
            }
        },
    )
    bb.turn = 30
    record = bb.record_interaction(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=106,
        action_name="cultivate",
        source="tensor_policy",
        score=0.9,
        urgency=0.1,
        proposal_count=1,
        legal_actions=["cultivate"],
        proposal_extra={"actor_context": {"unit_name": "Workers"}},
    )

    assert bb.metrics["stage2.settler.queue_age_turns"] == 14.0
    assert bb.metrics["stage2.settler.slow_queue_pressure"] == 1.0
    assert record["stage2_settler_timing"]["slow_queue_pressure"] is True
    assert any(
        item["kind"] == "stage2_slow_settler_queue"
        for item in bb.coordination_trace
    )


def test_city_context_exposes_stage2_queue_age_for_queue_city():
    bb = TeamBlackboard()
    bb.turn = 39
    bb.stage2_settler_timing = {
        "queue_turn": 26,
        "queue_city_id": "143",
        "slow_queue_pressure": True,
    }
    ctx = SimpleNamespace(blackboard=bb, observation={"city": {143: {"size": 2}}})

    actor = city_actor_context(
        ctx,
        143,
        {
            "city_size": 2,
            "current_production": "Settlers",
            "queue_completion_candidate": True,
            "candidate_legal_actions": ["city buy production"],
        },
    )

    assert actor["stage2_settler_queue_turn"] == 26
    assert actor["stage2_settler_queue_age_turns"] == 13
    assert actor["stage2_slow_settler_queue"] is True


def test_city_health_reports_slow_stage2_settler_queue_and_buy_readiness():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(42)
    bb.stage2_settler_timing = {
        "third_city_turn": 26,
        "queue_turn": 26,
        "queue_city_id": 143,
    }
    bb.metrics["stage2.settler.slow_queue_pressure"] = 1.0
    info = {
        "turn": 42,
        "my_player_id": 0,
        "available_actions": {
            "city": {
                143: {"city buy production": True},
            },
        },
    }
    obs = {
        "city": {
            121: {"owner": 0, "size": 3},
            126: {"owner": 0, "size": 2},
            143: {"owner": 0, "size": 3, "food_surplus": 4},
        },
    }

    Coordinator([CityHealthMonitorAdvisor()]).gather(obs, info, bb)

    queued = bb.city_health_plan["queued_settler"]
    assert bb.city_health_plan["status"] == "watch"
    assert bb.city_health_plan["production_bottleneck_count"] == 1
    assert queued["active"] is True
    assert queued["city_id"] == "143"
    assert queued["queue_age_turns"] == 16
    assert queued["slow_queue"] is True
    assert queued["buy_ready"] is True


def test_task_board_boosts_city_growth_for_slow_queued_settler():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(42)
    bb.goals.expansion_weight = 0.70
    bb.city_health_plan = {
        "status": "watch",
        "worst_risk": 0.45,
        "growth_blocker_count": 0,
        "queued_settler": {
            "active": True,
            "city_id": "143",
            "queue_age_turns": 16,
            "slow_queue": True,
            "buy_ready": True,
        },
    }
    ctx = RoleContext(
        observation={
            "city": {
                121: {"owner": 0, "size": 3},
                126: {"owner": 0, "size": 2},
                143: {"owner": 0, "size": 3},
            },
        },
        info={
            "turn": 42,
            "my_player_id": 0,
            "available_actions": {
                "city": {
                    143: {"city buy production": True},
                },
            },
        },
        blackboard=bb,
        already_planned_actors=set(),
    )

    board = build_tensor_task_board(ctx)

    growth_task = next(
        task for task in board["tasks"]
        if task["tensor_agent"] == "city_growth_executor"
    )
    assert growth_task["priority"] >= 0.90
    assert growth_task["evidence"]["queued_settler_active"] is True
    assert growth_task["evidence"]["queued_settler_city_id"] == "143"
    assert growth_task["evidence"]["queued_settler_age_turns"] == 16
    assert growth_task["evidence"]["queued_settler_buy_ready"] is True


def test_slow_stage2_queue_pressure_prefers_legal_buy_completion():
    tasks = [
        {
            "priority": 0.8,
            "objective": "increase city count with the next settler",
            "directive": "prefer settlers and complete queued settler output",
            "expected_action_categories": ["city_growth"],
        }
    ]
    actor = {
        "queue_completion_candidate": True,
        "stage2_settler_queue_age_turns": 13,
        "stage2_slow_settler_queue": True,
    }

    buy = governor_action_task_fit("city buy production", tasks, actor_context=actor)
    switch = governor_action_task_fit("produce Settlers", tasks, actor_context=actor)

    assert buy > switch


def test_queued_settler_replay_enriches_saved_buy_surface():
    record = _row(
        "seed818.json",
        42,
        "city",
        143,
        "city buy production",
        {
            "actor_kind": "city",
            "city_id": 143,
            "size": 3,
            "queue_completion_candidate": True,
        },
        source="tensor_policy",
        role="governor",
        legal_actions=[
            "city unwork 9 -2 0",
            "city unwork 3 0 1",
            "city buy production",
        ],
        stage2_settler_timing={
            "third_city_turn": 26,
            "queue_turn": 26,
            "queue_city_id": "143",
        },
    )

    records = _queued_settler_city_records([record])

    assert len(records) == 1
    actor = records[0]["actor_context"]
    assert actor["stage2_settler_queue_age_turns"] == 16
    assert actor["stage2_slow_settler_queue"] is True
    assert actor["gold_for_buy"] is True
    assert actor["effective_production"] == "Settlers"
    assert actor["tensor_tasks"][0]["tensor_agent"] == "city_growth_executor"


def test_queued_settler_replay_task_fit_prefers_completion_buy():
    record = _queued_settler_city_records([
        _row(
            "seed818.json",
            42,
            "city",
            143,
            "city buy production",
            {"actor_kind": "city", "city_id": 143},
            source="tensor_policy",
            role="governor",
            legal_actions=[
                "city unwork 9 -2 0",
                "city unwork 3 0 1",
                "city buy production",
            ],
            stage2_settler_timing={
                "third_city_turn": 26,
                "queue_turn": 26,
                "queue_city_id": "143",
            },
        )
    ])[0]

    winner, score = _task_fit_winner(record, record["legal_actions"])

    assert winner == "city buy production"
    assert score > 0.0


def test_queued_settler_replay_ignores_generic_or_completed_buy_surfaces():
    generic_buy = _row(
        "seed818.json",
        6,
        "city",
        121,
        "city buy production",
        {"actor_kind": "city", "city_id": 121},
        source="tensor_policy",
        role="governor",
        legal_actions=["city unwork 6 -1 1", "city buy production"],
    )
    completed_queue_buy = _row(
        "seed818.json",
        45,
        "city",
        143,
        "city buy production",
        {"actor_kind": "city", "city_id": 143, "queue_completion_candidate": True},
        source="tensor_policy",
        role="governor",
        legal_actions=["city unwork 9 -2 0", "city buy production"],
        stage2_settler_timing={
            "third_city_turn": 26,
            "queue_turn": 26,
            "queue_city_id": "143",
            "complete_turn": 43,
        },
    )

    assert _queued_settler_city_records([generic_buy, completed_queue_buy]) == []
