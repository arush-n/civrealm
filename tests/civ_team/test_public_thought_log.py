import json

from civrealm.civ_team.validation.thought_log import (
    LLMOnlyLogWriter,
    PublicThoughtLogWriter,
    build_public_thought_record,
)


def _snapshot(metrics=None):
    return {
        "turn": 3,
        "goals": {
            "expansion": 0.45,
            "military": 0.15,
            "tech": 0.25,
            "diplomacy": 0.15,
        },
        "environment_frame": {
            "phase": "founding",
            "summary": "turn=3 phase=founding cities=1 units=3 enemy_units=0 threat=0.00",
        },
        "government_plan": {
            "agenda": "growth",
            "doctrine": "expansion",
        },
        "government_delegations": {
            "strategist": {
                "mode": "delegate",
                "selected_subagents": ["settlement_planner", "research_planner"],
                "policy": "rules",
            },
        },
        "trace": [{
            "role": "governor",
            "source": "tensor_policy",
            "reason": "city policy",
            "action": {
                "ctrl_type": "city",
                "actor_id": 11,
                "action_name": "produce Settlers",
            },
        }],
        "memory": {
            "records": [
                {"namespace": "strategy.directive", "key": "latest"},
                {"namespace": "tensor_bridge", "key": "governor:11"},
            ],
        },
        "metrics": metrics or {
            "llm.call.strategist": 2.0,
            "goal_grounding.adjusted": 1.0,
            "goal_grounding.early_city_count_prioritizes_expansion": 1.0,
            "source_action.tensor_policy": 4.0,
        },
    }


def test_public_thought_record_summarizes_orchestrator_without_cot():
    record = build_public_thought_record(
        step=4,
        observation={},
        info={"turn": 3},
        action=("city", 11, "produce Settlers"),
        reward=1.0,
        snapshot=_snapshot(),
        growth_record={
            "own_city_count": 2,
            "own_unit_count": 4,
            "ai_count": 3,
            "player_count": 4,
        },
        previous_metrics={"llm.call.strategist": 1.0},
    )

    assert record["type"] == "public_thought"
    assert record["chain_of_thought_exposed"] is False
    assert "leader agenda was growth" in record["public_thought"]
    assert "New LLM calls were strategist=1" in record["public_thought"]
    assert "grounded for gameplay" in record["public_thought"]
    assert "governor[tensor_policy]" in record["public_thought"]
    assert record["evidence"]["growth"]["own_city_count"] == 2
    assert record["evidence"]["memory"]["record_count"] == 2
    assert record["evidence"]["goal_grounding_delta"]["adjusted"] == 1.0


def test_public_thought_writer_outputs_jsonl_and_metric_deltas(tmp_path):
    out = tmp_path / "thoughts.jsonl"
    writer = PublicThoughtLogWriter(str(out))

    writer.write_step(
        step=1,
        observation={},
        info={"turn": 1},
        action=("city", 11, "produce Settlers"),
        reward=0.0,
        snapshot=_snapshot(metrics={"llm.call.strategist": 1.0}),
    )
    writer.write_step(
        step=2,
        observation={},
        info={"turn": 1},
        action=("city", 11, "produce Settlers"),
        reward=0.0,
        snapshot=_snapshot(metrics={"llm.call.strategist": 2.0}),
    )

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]

    assert len(rows) == 2
    assert rows[0]["evidence"]["llm_call_delta"]["strategist"] == 1.0
    assert rows[1]["evidence"]["llm_call_delta"]["strategist"] == 1.0


def test_llm_only_log_writer_outputs_only_model_public_text(tmp_path):
    out = tmp_path / "llm_only.jsonl"
    writer = LLMOnlyLogWriter(str(out))

    snapshot = {
        "llm_outputs": [
            {
                "turn": 4,
                "agent": "strategist",
                "text": "GoalVector expansion=0.60; notes=settle quickly",
                "payload": {"expansion": 0.6},
            }
        ],
        "environment_frame": {"summary": "this must not be copied"},
        "trace": [{"action": {"action_name": "produce Settlers"}}],
    }
    writer.write_step(snapshot=snapshot)
    writer.write_step(snapshot=snapshot)

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows == [{
        "turn": 4,
        "agent": "strategist",
        "text": "GoalVector expansion=0.60; notes=settle quickly",
    }]
    assert "environment_frame" not in rows[0]
    assert "payload" not in rows[0]
    assert "action" not in rows[0]
