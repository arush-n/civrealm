from civrealm.civ_team.train.llm_feedback import build_feedback_dataset


def test_llm_feedback_dataset_builds_reflections_and_preferences():
    report = {
        "kind": "civteam.controlled_workflow_report.v1",
        "spec_path": "synthetic",
        "workflows": [
            {
                "id": "duel",
                "backend": "arena",
                "description": "synthetic duel",
                "ok": True,
                "metrics": {
                    "event_counts": {"science": 4, "diplomacy": 2},
                    "relations": {"0:1": 0.4},
                    "final_scores": {"0": 12.0, "1": 8.0},
                    "final_civs": {
                        "0": {"cities": 2, "military": 1, "tech_count": 2},
                        "1": {"cities": 1, "military": 3, "tech_count": 0},
                    },
                },
            },
            {
                "id": "slice",
                "backend": "extracted_freeciv",
                "ok": True,
                "metrics": {"legal_rate": 1.0},
            },
        ],
    }

    dataset = build_feedback_dataset(report)

    assert dataset["counts"]["reflection_memory"] == 2
    assert dataset["counts"]["preference_pairs"] == 1
    assert dataset["reflection_memory"][0]["sim_details"]["event_counts"]["science"] == 4
    pair = dataset["preference_pairs"][0]
    assert pair["chosen"]["civ_id"] == "0"
    assert pair["rejected"]["civ_id"] == "1"
    assert pair["margin"] == 4.0
    assert "workflow_preference" in pair["tags"]


def test_llm_feedback_dataset_omits_tied_preference_pairs():
    dataset = build_feedback_dataset({
        "workflows": [{
            "id": "tie",
            "backend": "arena",
            "metrics": {"final_scores": {"0": 5.0, "1": 5.0}},
        }],
    })

    assert dataset["counts"]["reflection_memory"] == 1
    assert dataset["counts"]["preference_pairs"] == 0
