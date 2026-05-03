import json

from civrealm.civ_team.train.promotion import (
    PromotionThresholds,
    evaluate_bc_promotion,
    maybe_promote_checkpoint,
)


def _training_report(**overrides):
    data = {
        "examples": 200,
        "action_accuracy": 0.55,
        "category_accuracy": 0.85,
        "top3_action_accuracy": 0.75,
        "validation_examples": 20,
        "validation": {
            "action_accuracy": 0.45,
            "category_accuracy": 0.75,
        },
        "role_counts": {"engineer": 100, "governor": 100},
        "ctrl_counts": {"unit": 100, "city": 100},
        "category_counts": {"settlement": 40},
    }
    data.update(overrides)
    return data


def _trace_row(source="tensor_policy", role="engineer", ctrl_type="unit",
               action_name="build city", tensor_agent="settlement_executor"):
    return {
        "type": "action",
        "turn": 1,
        "role": role,
        "source": source,
        "tensor_agent": tensor_agent,
        "action": {"ctrl_type": ctrl_type, "actor_id": 1, "action_name": action_name},
        "action_tuple": [ctrl_type, 1, action_name],
        "legal_actions": [action_name, "move North"],
        "goal": {
            "expansion": 0.5,
            "military": 0.1,
            "tech": 0.2,
            "diplomacy": 0.2,
        },
    }


def _summary():
    return {
        "type": "summary",
        "snapshot": {
            "metrics": {
                "goal_source.llm": 1.0,
                "source_action.tensor_policy": 1.0,
            }
        },
    }


def _growth(own_cities=2, own_units=3, third_city_turn=None,
            fourth_city_turn=None, fifth_city_turn=None,
            wonder_count=0, first_wonder_turn=None,
            turn_end=30, seed=None):
    per_turn = []
    if third_city_turn is not None:
        per_turn.extend([
            {"turn": max(1, int(third_city_turn) - 1), "own_city_count": 2},
            {"turn": int(third_city_turn), "own_city_count": 3},
        ])
    if fourth_city_turn is not None:
        per_turn.extend([
            {"turn": max(1, int(fourth_city_turn) - 1), "own_city_count": 3},
            {"turn": int(fourth_city_turn), "own_city_count": 4},
        ])
    if fifth_city_turn is not None:
        per_turn.extend([
            {"turn": max(1, int(fifth_city_turn) - 1), "own_city_count": 4},
            {"turn": int(fifth_city_turn), "own_city_count": 5},
        ])
    if first_wonder_turn is not None:
        per_turn.append({
            "turn": int(first_wonder_turn),
            "own_city_count": max(own_cities, 1),
            "wonder_count": max(1, int(wonder_count or 1)),
        })
    per_turn.sort(key=lambda row: int(row.get("turn", 0)))
    return {
        "ok": True,
        "seed": seed,
        "turn_end": turn_end,
        "observed_player_count_max": 4,
        "observed_ai_count_max": 3,
        "per_turn": per_turn,
        "last": {
            "own_city_count": own_cities,
            "own_unit_count": own_units,
            "wonder_count": wonder_count,
        },
        "game_results": {"score": {"wonders": wonder_count}},
    }


def test_promotion_gate_passes_with_metrics_and_live_trace(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is True
    assert report.trace_checks[0].source_counts["tensor_policy"] == 1
    assert report.trace_checks[0].role_counts["engineer"] == 1
    assert report.trace_checks[0].ctrl_counts["unit"] == 1
    assert report.trace_checks[0].tensor_agent_counts["settlement_executor"] == 1


def test_promotion_gate_rejects_weak_or_heuristic_candidate(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    report_path.write_text(
        json.dumps(_training_report(examples=3, action_accuracy=0.1)),
        encoding="utf-8",
    )
    trace_path.write_text(
        json.dumps(_trace_row(source="heuristic")) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is False
    assert any("examples" in reason for reason in report.reasons)
    assert any("heuristic" in reason or "tensor_policy" in reason for reason in report.reasons)


def test_promotion_gate_rejects_growth_regression(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(json.dumps(_growth(own_cities=2, own_units=3)), encoding="utf-8")
    baseline_growth.write_text(json.dumps(_growth(own_cities=2, own_units=4)), encoding="utf-8")

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is False
    assert any("own_unit_count" in reason for reason in report.reasons)


def test_promotion_gate_rejects_equal_growth_when_growth_reports_are_supplied(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(json.dumps(_growth(own_cities=2, own_units=3)), encoding="utf-8")
    baseline_growth.write_text(json.dumps(_growth(own_cities=2, own_units=3)), encoding="utf-8")

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is False
    assert any("growth improvement" in reason for reason in report.reasons)


def test_promotion_gate_accepts_unit_drop_when_city_count_improves(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(json.dumps(_growth(own_cities=3, own_units=2)), encoding="utf-8")
    baseline_growth.write_text(json.dumps(_growth(own_cities=2, own_units=4)), encoding="utf-8")

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is True
    assert not any("own_unit_count" in reason for reason in report.reasons)


def test_promotion_gate_rejects_wonder_regression_even_when_city_count_improves(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(own_cities=4, own_units=6, wonder_count=0)),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(own_cities=3, own_units=6, wonder_count=1, first_wonder_turn=28)),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is False
    assert any("wonder_count=0 below baseline 1" in reason for reason in report.reasons)


def test_promotion_gate_rejects_later_third_city_when_final_growth_ties(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(own_cities=3, own_units=8, third_city_turn=25)),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(own_cities=3, own_units=8, third_city_turn=23)),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is False
    assert report.growth["candidate"]["third_city_turn"] == 25
    assert report.growth["baseline"]["third_city_turn"] == 23
    assert any("third_city_turn=25 later than baseline 23" in reason for reason in report.reasons)


def test_promotion_gate_accepts_faster_third_city_when_final_growth_ties(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(own_cities=3, own_units=8, third_city_turn=21)),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(own_cities=3, own_units=8, third_city_turn=23)),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is True
    assert report.growth["candidate"]["third_city_turn"] == 21
    assert not any("growth improvement" in reason for reason in report.reasons)


def test_promotion_gate_rejects_later_fourth_city_when_final_growth_ties(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(own_cities=4, own_units=8, third_city_turn=18, fourth_city_turn=35)),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(own_cities=4, own_units=8, third_city_turn=18, fourth_city_turn=31)),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is False
    assert report.growth["candidate"]["fourth_city_turn"] == 35
    assert report.growth["baseline"]["fourth_city_turn"] == 31
    assert any("fourth_city_turn=35 later than baseline 31" in reason for reason in report.reasons)


def test_promotion_gate_accepts_faster_fourth_city_when_final_growth_ties(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(own_cities=4, own_units=8, third_city_turn=18, fourth_city_turn=29)),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(own_cities=4, own_units=8, third_city_turn=18, fourth_city_turn=31)),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is True
    assert report.growth["candidate"]["fourth_city_turn"] == 29
    assert not any("growth improvement" in reason for reason in report.reasons)


def test_promotion_gate_rejects_missed_fifth_city_when_baseline_reaches_it(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(
            own_cities=4,
            own_units=8,
            third_city_turn=16,
            fourth_city_turn=33,
        )),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(
            own_cities=5,
            own_units=8,
            third_city_turn=25,
            fourth_city_turn=32,
            fifth_city_turn=37,
        )),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is False
    assert report.growth["candidate"]["fifth_city_turn"] == 0
    assert report.growth["baseline"]["fifth_city_turn"] == 37
    assert any("missed fifth city reached by baseline turn 37" in reason for reason in report.reasons)


def test_promotion_gate_rejects_later_fifth_city_when_final_growth_ties(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(
            own_cities=5,
            own_units=8,
            third_city_turn=16,
            fourth_city_turn=32,
            fifth_city_turn=40,
        )),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(
            own_cities=5,
            own_units=8,
            third_city_turn=25,
            fourth_city_turn=32,
            fifth_city_turn=37,
        )),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is False
    assert report.growth["candidate"]["fifth_city_turn"] == 40
    assert report.growth["baseline"]["fifth_city_turn"] == 37
    assert any("fifth_city_turn=40 later than baseline 37" in reason for reason in report.reasons)


def test_promotion_gate_does_not_treat_lower_turn_end_as_regression_when_step_capped(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(
            own_cities=3,
            own_units=6,
            third_city_turn=16,
            turn_end=17,
        )),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(
            own_cities=3,
            own_units=3,
            third_city_turn=16,
            turn_end=21,
        )),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is True
    assert report.growth["candidate"]["turn_end"] == 17
    assert report.growth["baseline"]["turn_end"] == 21
    assert not any("turn_end" in reason for reason in report.reasons)


def test_promotion_gate_rejects_wonder_regression_when_growth_ties(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(own_cities=4, own_units=8, fourth_city_turn=30, wonder_count=0)),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(own_cities=4, own_units=8, fourth_city_turn=30, wonder_count=1, first_wonder_turn=42)),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is False
    assert report.growth["candidate"]["wonder_count"] == 0
    assert report.growth["baseline"]["wonder_count"] == 1
    assert any("wonder_count=0 below baseline 1" in reason for reason in report.reasons)


def test_promotion_gate_pairs_growth_reports_by_seed(tmp_path):
    report_path = tmp_path / "report.json"
    trace_a = tmp_path / "trace_a.jsonl"
    trace_b = tmp_path / "trace_b.jsonl"
    cand_1 = tmp_path / "candidate_seed1.json"
    cand_2 = tmp_path / "candidate_seed2.json"
    base_2 = tmp_path / "baseline_seed2.json"
    base_1 = tmp_path / "baseline_seed1.json"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    for trace_path in (trace_a, trace_b):
        trace_path.write_text(
            json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
            encoding="utf-8",
        )
    cand_1.write_text(
        json.dumps(_growth(own_cities=3, own_units=5, third_city_turn=14, seed=1)),
        encoding="utf-8",
    )
    cand_2.write_text(
        json.dumps(_growth(own_cities=3, own_units=5, third_city_turn=16, seed=2)),
        encoding="utf-8",
    )
    # Deliberately reversed order. Seed matching should avoid comparing
    # candidate seed 1 against baseline seed 2.
    base_2.write_text(
        json.dumps(_growth(own_cities=3, own_units=4, third_city_turn=16, seed=2)),
        encoding="utf-8",
    )
    base_1.write_text(
        json.dumps(_growth(own_cities=3, own_units=4, third_city_turn=14, seed=1)),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_a, trace_b],
        candidate_growth_report=[cand_1, cand_2],
        baseline_growth_report=[base_2, base_1],
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=2,
        ),
    )

    assert report.promote is True
    assert report.growth["pairs"][0]["baseline_path"].endswith("baseline_seed1.json")
    assert report.growth["pairs"][1]["baseline_path"].endswith("baseline_seed2.json")
    assert not any("third_city_turn" in reason for reason in report.reasons)


def test_stage2_promotion_requires_city_or_wonder_improvement_not_just_units(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(
        json.dumps(_training_report(objective_id="fourth_city_first_wonder")),
        encoding="utf-8",
    )
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(own_cities=3, own_units=7, third_city_turn=16)),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(own_cities=3, own_units=3, third_city_turn=16)),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is False
    assert any("fourth-city/wonder improvement" in reason for reason in report.reasons)


def test_stage2_promotion_accepts_actual_fourth_city_improvement(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(
        json.dumps(_training_report(objective_id="fourth_city_first_wonder")),
        encoding="utf-8",
    )
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(own_cities=4, own_units=7, fourth_city_turn=28)),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(own_cities=3, own_units=7)),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert report.promote is True
    assert report.warnings == ["wonder_seed_hits=0 below target 1"]


def test_stage2_promotion_rejects_without_fourth_city_seed_hit(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(
        json.dumps(_training_report(objective_id="fourth_city_first_wonder")),
        encoding="utf-8",
    )
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(own_cities=3, own_units=8, third_city_turn=16)),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(own_cities=3, own_units=6, third_city_turn=16)),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
            min_fourth_city_seeds=1,
        ),
    )

    assert report.promote is False
    assert "fourth_city_seed_hits=0 below minimum 1" in report.reasons


def test_stage2_promotion_rejects_third_city_regression_beyond_allowed_lag(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    candidate_growth = tmp_path / "candidate_growth.json"
    baseline_growth = tmp_path / "baseline_growth.json"
    report_path.write_text(
        json.dumps(_training_report(objective_id="fourth_city_first_wonder")),
        encoding="utf-8",
    )
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    candidate_growth.write_text(
        json.dumps(_growth(
            own_cities=4,
            own_units=8,
            third_city_turn=20,
            fourth_city_turn=30,
        )),
        encoding="utf-8",
    )
    baseline_growth.write_text(
        json.dumps(_growth(own_cities=3, own_units=6, third_city_turn=14)),
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        candidate_growth_report=candidate_growth,
        baseline_growth_report=baseline_growth,
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
            max_third_city_regression_turns=2,
        ),
    )

    assert report.promote is False
    assert any("third_city_turn=20 more than 2 turns later" in reason for reason in report.reasons)


def test_maybe_promote_checkpoint_only_copies_on_pass(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    source = tmp_path / "candidate.pt"
    target = tmp_path / "default.pt"
    source.write_text("candidate", encoding="utf-8")
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    report = evaluate_bc_promotion(
        report_path,
        candidate_checkpoint=source,
        target_checkpoint=target,
        trace_paths=[trace_path],
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
        ),
    )

    assert maybe_promote_checkpoint(report) is True
    assert target.read_text(encoding="utf-8") == "candidate"


def test_promotion_gate_rejects_too_few_live_traces_by_default(tmp_path):
    report_path = tmp_path / "report.json"
    trace_path = tmp_path / "trace.jsonl"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    trace_path.write_text(
        json.dumps(_trace_row()) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )

    report = evaluate_bc_promotion(
        report_path,
        trace_paths=[trace_path],
        thresholds=PromotionThresholds(min_examples=10, min_validation_examples=1),
    )

    assert report.promote is False
    assert any("live_traces" in reason for reason in report.reasons)


def test_promotion_gate_can_require_live_city_growth_actions(tmp_path):
    report_path = tmp_path / "report.json"
    weak_trace = tmp_path / "weak_trace.jsonl"
    strong_trace = tmp_path / "strong_trace.jsonl"
    report_path.write_text(json.dumps(_training_report()), encoding="utf-8")
    weak_trace.write_text(
        json.dumps(_trace_row(role="engineer")) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )
    strong_trace.write_text(
        json.dumps(_trace_row(
            role="governor",
            ctrl_type="city",
            action_name="produce Settlers",
            tensor_agent="city_growth_executor",
        )) + "\n" + json.dumps(_summary()) + "\n",
        encoding="utf-8",
    )

    weak = evaluate_bc_promotion(
        report_path,
        trace_paths=[weak_trace],
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
            min_city_growth_actions=1,
        ),
    )
    strong = evaluate_bc_promotion(
        report_path,
        trace_paths=[strong_trace],
        thresholds=PromotionThresholds(
            min_examples=10,
            min_validation_examples=1,
            min_live_traces=1,
            min_city_growth_actions=1,
            min_governor_actions=1,
            min_city_actions=1,
        ),
    )

    assert weak.promote is False
    assert any("city_growth_executor actions=0" in reason for reason in weak.reasons)
    assert strong.promote is True
    assert strong.trace_checks[0].role_counts["governor"] == 1
    assert strong.trace_checks[0].ctrl_counts["city"] == 1
    assert strong.trace_checks[0].tensor_agent_counts["city_growth_executor"] == 1
