import json

from civrealm.civ_team.validation.system_flaw_audit import audit_system_flaws


def test_system_flaw_audit_passes_current_context_contract_without_traces():
    report = audit_system_flaws([])

    assert report["context"]["ok"] is True
    assert not report["findings"]
    assert report["context"]["swarm_chars"] > 0


def test_system_flaw_audit_flags_public_thought_without_grounding(tmp_path):
    trace = tmp_path / "old_public.jsonl"
    trace.write_text(
        json.dumps({
            "kind": "civteam.public_thought.v1",
            "step": 1,
            "evidence": {
                "selected_action": {"source": "heuristic"},
            },
        }) + "\n",
        encoding="utf-8",
    )

    report = audit_system_flaws([trace])
    codes = {finding["code"] for finding in report["findings"]}

    assert "public_thought.missing_goal_grounding" in codes
    assert "trace.high_fallback_share" in codes


def test_system_flaw_audit_accepts_model_mixed_trace(tmp_path):
    trace = tmp_path / "model_trace.jsonl"
    rows = [
        {"type": "action", "role": "engineer", "source": "tensor_policy"},
        {"type": "action", "role": "science", "source": "llm"},
        {
            "type": "summary",
            "snapshot": {"metrics": {"source_action.tensor_policy": 1}},
        },
    ]
    trace.write_text(
        "\n".join(json.dumps(row) for row in rows),
        encoding="utf-8",
    )

    report = audit_system_flaws([trace])

    assert report["traces"][0]["ok"] is True
    assert report["traces"][0]["source_counts"]["tensor_policy"] == 1


def test_system_flaw_audit_flags_live_report_with_missed_third_city(tmp_path):
    report_path = tmp_path / "live_report.json"
    report_path.write_text(
        json.dumps({
            "type": "docker_multiciv_growth_report",
            "turn_end": 40,
            "last": {
                "turn": 40,
                "own_city_count": 2,
                "source_counts": {"tensor_policy": 20, "llm": 4},
            },
            "interaction_summary": {
                "source_totals": {"tensor_policy": 20, "llm": 4},
            },
            "scorelog_summary": {
                "players": [
                    {"is_me": True, "cities": {"last": 2}},
                    {"is_me": False, "cities": {"last": 5}},
                ],
            },
        }),
        encoding="utf-8",
    )

    report = audit_system_flaws([report_path])
    codes = {finding["code"] for finding in report["findings"]}

    assert "outcome.third_city_missed" in codes
    assert "outcome.trailing_ai_city_count" in codes


def test_system_flaw_audit_flags_high_null_action_rate(tmp_path):
    report_path = tmp_path / "idle_report.json"
    report_path.write_text(
        json.dumps({
            "type": "docker_multiciv_growth_report",
            "turn_end": 8,
            "last": {
                "turn": 8,
                "own_city_count": 2,
                "source_counts": {"tensor_policy": 8, "llm": 1},
            },
            "interaction_summary": {
                "source_totals": {"tensor_policy": 8, "llm": 1},
            },
            "action_summary": {
                "env_steps": 12,
                "selected_actions": 8,
                "null_actions": 4,
                "null_action_rate": 0.3333,
                "turn_boundary_null_actions": 1,
                "idle_null_actions": 3,
                "idle_null_action_rate": 0.25,
                "null_action_steps_sample": [4, 8, 11, 12],
                "idle_null_action_steps_sample": [8, 11, 12],
            },
            "scorelog_summary": {"players": []},
        }),
        encoding="utf-8",
    )

    report = audit_system_flaws([report_path])
    codes = {finding["code"] for finding in report["findings"]}

    assert "trace.high_null_action_rate" in codes
