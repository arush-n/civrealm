import json

from civrealm.civ_team.train.interaction_audit import (
    audit_trace_records,
    counterfactual_command_sensitivity,
)
from civrealm.civ_team.train.hierarchy import records_to_commanded_examples


def _record(role, source, ctrl_type, action_name, *,
            legal=None, goal=None, turn=1):
    legal = legal or [action_name, "other legal"]
    goal = goal or {
        "expansion": 0.6,
        "military": 0.1,
        "tech": 0.2,
        "diplomacy": 0.1,
        "build_focus": ["Settlers"],
        "tech_focus": ["Trade"],
    }
    return {
        "type": "action",
        "turn": turn,
        "role": role,
        "source": source,
        "score": 0.8,
        "urgency": 0.1,
        "proposal_count": 3,
        "goal": goal,
        "fronts": {"max_threat": 0.0, "mean_trust": 0.5},
        "city_plans": {
            "121": {"focus": "growth", "keywords": ["settlers"]}
        },
        "strategic_flags": {"need_defense": False, "need_diplomacy": False},
        "subagent_reports": {
            "city_plan": {"report": {"city_count": 1}},
            "settlement_planner": {"report": {"posture": "produce_settlers"}},
        },
        "action": {
            "ctrl_type": ctrl_type,
            "actor_id": 121 if ctrl_type == "city" else "cur_player",
            "action_name": action_name,
        },
        "action_tuple": [
            ctrl_type,
            121 if ctrl_type == "city" else "cur_player",
            action_name,
        ],
        "legal_actions": legal,
    }


def _summary():
    return {
        "type": "summary",
        "snapshot": {
            "metrics": {
                "goal_source.llm": 1.0,
                "source_action.tensor_policy": 1.0,
                "source_action.llm": 1.0,
            }
        },
    }


def _civilization_trace():
    return [
        _record("governor", "tensor_policy", "city", "produce Settlers"),
        _record("science", "llm", "tech", "set tech goal Trade 84"),
        _record("engineer", "heuristic", "unit", "build city",
                goal={"expansion": 0.7, "military": 0.1, "tech": 0.1, "diplomacy": 0.1}),
        _record("engineer", "heuristic", "unit", "build road"),
        _record("engineer", "heuristic", "unit", "move North"),
        _record("economy", "heuristic", "gov", "set sci lux tax 50 0 50"),
    ]


def test_interaction_audit_passes_grounded_hierarchical_trace():
    records = _civilization_trace() + [_summary()]

    report = audit_trace_records(records)

    assert report["ok"] is True
    assert report["checks"]["tensor_reads_command_context"] is True
    assert report["metrics"]["legality_rate"] == 1.0
    assert report["category_counts"]["city_growth"] == 1


def test_interaction_audit_fails_illegal_or_uncoupled_trace():
    bad = _record(
        "governor",
        "tensor_policy",
        "city",
        "produce Settlers",
        legal=["produce Warriors"],
    )
    bad["city_plans"] = {}
    records = [bad, _summary()]

    report = audit_trace_records(records)

    assert report["ok"] is False
    assert report["checks"]["grounded_legal_actions"] is False
    assert report["checks"]["tensor_reads_command_context"] is False
    assert report["failure_examples"]["illegal"]


def test_interaction_audit_fails_role_ownership_violation():
    bad = _record("governor", "heuristic", "unit", "move North")
    records = [bad, _summary()]

    report = audit_trace_records(records)

    assert report["ok"] is False
    assert report["checks"]["role_ownership_respected"] is False
    assert report["failure_examples"]["ownership"][0]["role"] == "governor"


def test_counterfactual_command_sensitivity_is_not_decorative():
    examples = records_to_commanded_examples([
        _record("governor", "tensor_policy", "city", "produce Settlers"),
        _record("science", "llm", "tech", "set tech goal Trade 84"),
        _record("diplomat", "llm", "dipl", "add clause Ceasefire 1 0 3"),
    ])

    sensitivity = counterfactual_command_sensitivity(examples)

    assert sensitivity["examples"] == 3
    assert sensitivity["mean_range"] > 0.0
    assert set(sensitivity["winning_commands"]).issubset(
        {"expansion", "military", "tech", "diplomacy"}
    )


def test_interaction_audit_cli_report_shape_is_json_serializable(tmp_path):
    path = tmp_path / "trace.jsonl"
    records = _civilization_trace() + [_summary()]
    path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")

    report = audit_trace_records(records)

    assert json.loads(json.dumps(report))["ok"] is True
