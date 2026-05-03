from civrealm.civ_team.validation.e2e_matrix import (
    run_diverse_e2e_report,
    run_mode_trace_audit,
)
from tests.civ_team.trace_fixtures import write_fixture_trace


def test_mode_trace_audit_is_mode_aware_for_heuristic_baseline(tmp_path):
    trace = write_fixture_trace(tmp_path / "heuristic.jsonl", mode="heuristic")
    report = run_mode_trace_audit(
        "heuristic",
        trace,
    )

    assert report["ok"] is True
    assert report["evidence"]["has_heuristic_actions"] is True
    assert report["evidence"]["has_llm_goal"] is False


def test_mode_trace_audit_requires_llm_goal_for_government_hybrid(tmp_path):
    trace = write_fixture_trace(tmp_path / "government_hybrid.jsonl", mode="government_hybrid")
    report = run_mode_trace_audit(
        "government_hybrid",
        trace,
    )

    assert report["ok"] is True
    assert report["evidence"]["has_llm_goal"] is True
    assert report["evidence"]["has_tensor_actions"] is True


def test_diverse_e2e_report_shape_uses_multiple_env_surfaces(tmp_path):
    out = tmp_path / "matrix.json"
    heuristic = write_fixture_trace(tmp_path / "heuristic.jsonl", mode="heuristic")
    hybrid = write_fixture_trace(tmp_path / "government_hybrid.jsonl", mode="government_hybrid")
    report = run_diverse_e2e_report(
        live_matrix={
            "heuristic": heuristic,
            "government_hybrid": hybrid,
        },
        extracted_paths=(
            "proof_of_concepts/extracted_freeciv/balanced_civ_24.json",
            "proof_of_concepts/extracted_freeciv/diplomacy_3.json",
        ),
        arena_turns=4,
        out=out,
    )

    assert report["ok"] is True
    assert report["live"]["mode_count"] == 2
    assert len(report["extracted"]) == 2
    assert report["arena"]["match_count"] == 4
    assert out.exists()
