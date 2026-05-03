from pathlib import Path

from civrealm.civ_team.validation.workflow_scenarios import (
    load_workflow_specs,
    run_workflow_spec,
    run_workflow_suite,
)


def test_controlled_workflow_specs_are_outcome_based_not_action_scripts():
    specs = load_workflow_specs()

    assert specs["workflows"]
    for workflow in specs["workflows"]:
        assert "expected_actions" not in workflow
        assert "action_sequence" not in workflow
        assert workflow.get("expect")


def test_controlled_workflow_suite_passes_poc_scenarios(tmp_path):
    out = tmp_path / "workflow_report.json"

    report = run_workflow_suite(out=out)

    assert report["ok"] is True
    assert report["workflow_count"] >= 4
    assert out.exists()


def test_controlled_workflow_fails_when_doctrine_expectation_is_impossible():
    spec = {
        "id": "impossible_settler_race",
        "backend": "arena",
        "scenario_id": "settler_race",
        "turns": 2,
        "agents": {"0": "balanced", "1": "balanced"},
        "expect": {
            "role_complete": True,
            "min_final_civ": {"0": {"cities": 99}},
        },
    }

    result = run_workflow_spec(spec)

    assert result["ok"] is False
    assert any("cities" in error for error in result["errors"])


def test_controlled_workflow_extracted_slice_reports_legal_rate():
    spec = {
        "id": "small_extracted_probe",
        "backend": "extracted_freeciv",
        "path": "proof_of_concepts/extracted_freeciv/diplomacy_3.json",
        "max_slices": 3,
        "max_steps": 8,
        "expect": {"min_actions": 3, "min_legal_rate": 1.0},
    }

    result = run_workflow_spec(spec)

    assert result["ok"] is True
    assert result["metrics"]["legal_rate"] == 1.0
    assert Path(spec["path"]).exists()
