from civrealm.civ_team.runtime.observability.narration import NeutralScribe, bias_audit
from civrealm.civ_team.validation.workflow_learning import run_learning_probe
from civrealm.civ_team.validation.workflow_scenarios import run_workflow_suite


def test_neutral_scribe_adds_learning_narrative_without_loaded_terms():
    report = run_learning_probe(
        scenario_id="border_war",
        opponent_style="military",
        episodes=6,
        turns=8,
    )

    narrative = report["narrative"]

    assert narrative["kind"] == "civteam.neutral_scribe.v1"
    assert narrative["bias_audit"]["ok"] is True
    assert len(narrative["episodes"]) == 6
    assert "selected the" in narrative["episodes"][0]["sentences"][0]
    assert "score delta" in " ".join(narrative["episodes"][0]["sentences"])


def test_neutral_scribe_adds_workflow_narrative_without_action_scripts(tmp_path):
    report = run_workflow_suite(out=tmp_path / "workflow.json")

    narrative = report["narrative"]
    text = " ".join(
        sentence
        for workflow in narrative["workflows"]
        for sentence in workflow["sentences"]
    )

    assert narrative["bias_audit"]["ok"] is True
    assert "action_sequence" not in text
    assert "Event counts were" in text


def test_bias_audit_flags_loaded_words_when_present():
    audit = bias_audit("The move was brilliant and crushed the opponent.")

    assert audit["ok"] is False
    assert "brilliant" in audit["flagged_terms"]
    assert "crushed" in audit["flagged_terms"]


def test_neutral_scribe_can_narrate_existing_report_shape():
    report = {
        "kind": "civteam.workflow_learning_probe.v1",
        "scenario_id": "border_war",
        "episodes": 1,
        "turns": 4,
        "chosen_styles": ["military"],
        "post_training_style": "military",
        "episode_reports": [{
            "episode": 0,
            "chosen_style": "military",
            "score_delta": 2.5,
            "memory_reads": [],
            "reasoning_summary": {"score_ranking": ["military", "science"]},
            "metrics": {
                "relations": {"0:1": -0.5},
                "final_scores": {"0": 10, "1": 7.5},
                "final_civs": {
                    "0": {
                        "cities": 2,
                        "population": 3,
                        "military": 4,
                        "tech_count": 1,
                        "gold_bucket": 0,
                    }
                },
            },
        }],
    }

    narrative = NeutralScribe().narrate_learning_report(report)

    assert narrative["bias_audit"]["ok"] is True
    assert "Recorded relation values" in narrative["episodes"][0]["sentences"][3]
