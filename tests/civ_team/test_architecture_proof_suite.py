from civrealm.civ_team.validation.proof_suite import (
    run_arena_proofs,
    run_bc_promotion_regression_proof,
    run_bc_stage2_promotion_regression_proof,
    run_extracted_slice_proof,
    run_full_proof_suite,
    run_trace_proof,
)
from tests.civ_team.trace_fixtures import write_fixture_trace


def test_trace_proof_accepts_generated_boundary_probe(tmp_path):
    trace = write_fixture_trace(tmp_path / "hybrid.jsonl", mode="government_hybrid")
    report = run_trace_proof(trace)

    assert report["ok"] is True
    assert report["smoke"]["ok"] is True
    assert report["information_flow"]["has_agent_to_agent"] is True
    assert report["handoffs"]["has_action_handoff"] is True
    assert report["agent_design"]["ok"] is True


def test_extracted_slice_proof_runs_civteam_without_docker():
    report = run_extracted_slice_proof(
        "proof_of_concepts/extracted_freeciv/balanced_civ_24.json",
        max_slices=8,
    )

    assert report["oracle"]["ok"] is True
    assert report["civteam"]["legal_rate"] >= 0.95
    assert report["civteam"]["actions"] > 0


def test_arena_proofs_cover_complete_multi_role_civs():
    report = run_arena_proofs(max_turns=4)

    assert report["ok"] is True
    assert report["match_count"] == 4
    assert all(match["role_complete"] for match in report["matches"])
    assert all(match["diverse_events"] for match in report["matches"])


def test_bc_promotion_regression_proof_uses_third_city_gate(tmp_path):
    report_path = tmp_path / "bc_promotion.json"
    report_path.write_text(
        """
        {
          "promote": true,
          "checkpoint_promoted": true,
          "candidate_checkpoint": "ckpts/civ_team/executor_bc_agent_state.pt",
          "growth": {
            "candidate": {
              "mean_own_city_count": 2.67,
              "mean_own_unit_count": 9.0
            },
            "pairs": [
              {"candidate": {"own_city_count": 3}},
              {"candidate": {"own_city_count": 3}},
              {"candidate": {"own_city_count": 2}}
            ]
          }
        }
        """,
        encoding="utf-8",
    )

    report = run_bc_promotion_regression_proof(report_path)

    assert report["ok"] is True
    assert report["third_city_hits"] == 2


def test_bc_stage2_promotion_regression_proof_uses_fourth_city_gate(tmp_path):
    report_path = tmp_path / "bc_stage2_promotion.json"
    report_path.write_text(
        """
        {
          "promote": true,
          "checkpoint_promoted": true,
          "candidate_checkpoint": "ckpts/civ_team/executor_bc_stage2.pt",
          "warnings": ["wonder_seed_hits=0 below target 1"],
          "growth": {
            "candidate": {
              "mean_own_city_count": 3.67
            },
            "pairs": [
              {"candidate": {"own_city_count": 4, "fourth_city_turn": 29}},
              {"candidate": {"own_city_count": 3}},
              {"candidate": {"own_city_count": 4, "fourth_city_turn": 35}}
            ]
          }
        }
        """,
        encoding="utf-8",
    )

    report = run_bc_stage2_promotion_regression_proof(report_path)

    assert report["ok"] is True
    assert report["fourth_city_hits"] == 2
    assert report["wonder_hits"] == 0


def test_bc_stage2_promotion_regression_proof_skips_missing_report(tmp_path):
    report = run_bc_stage2_promotion_regression_proof(tmp_path / "missing.json")

    assert report["ok"] is True
    assert report["skipped"] is True


def test_full_proof_suite_shape(tmp_path):
    out = tmp_path / "proof.json"
    trace = write_fixture_trace(tmp_path / "hybrid.jsonl", mode="government_hybrid")
    report = run_full_proof_suite(
        trace_paths=(trace,),
        extracted_path="proof_of_concepts/extracted_freeciv/balanced_civ_24.json",
        out=out,
    )

    assert report["ok"] is True
    assert out.exists()
    assert report["traces"][0]["ok"] is True
    assert report["bc_promotion_regression"]["ok"] is True
    assert report["bc_stage2_promotion_regression"]["ok"] is True
