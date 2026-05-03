import json
import os

from civrealm.civ_team.validation.strategic_divergence_benchmark import (
    rescore_strategic_divergence_reports,
    run_strategic_divergence_benchmark,
)
from civrealm.civ_team.validation.strategic_divergence_config import (
    StrategicVariant,
)


def test_strategic_divergence_benchmark_sets_fixed_goals_and_detects_divergence(monkeypatch):
    monkeypatch.setenv("CIVTEAM_FIXED_GOAL_JSON", "preserve-me")
    seen = []

    def fake_runner(args):
        fixed_goal = json.loads(os.environ["CIVTEAM_FIXED_GOAL_JSON"])
        name = "military" if fixed_goal["military"] > fixed_goal["expansion"] else "expansion"
        seen.append((name, args.seed, args.source_policy, args.sync_strategist))
        if name == "military":
            agenda = doctrine = "military"
            tasks = ["field_defense_executor", "city_defense_executor"]
            roles = {"military": 3, "governor": 1}
        else:
            agenda = doctrine = "expansion"
            tasks = ["settlement_executor", "city_growth_executor"]
            roles = {"engineer": 4, "governor": 2}
        return {
            "ok": True,
            "errors": [],
            "turn_end": 8,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 2, "own_unit_count": 5},
            "interaction_summary": {
                "source_totals": {"tensor_policy": 5},
                "role_totals": roles,
            },
            "team_snapshot": {
                "government_plan": {"agenda": agenda, "doctrine": doctrine},
                "tensor_task_board": {
                    "tasks": [{"tensor_agent": task} for task in tasks]
                },
            },
        }

    report = run_strategic_divergence_benchmark(
        seed=777,
        max_turns=8,
        max_steps=50,
        runner=fake_runner,
        variants=[
            StrategicVariant(
                name="expansion",
                goal={"expansion": 0.8, "military": 0.1},
                expected_agenda="expansion",
                expected_doctrine="expansion",
                expected_task_agents=["settlement_executor"],
            ),
            StrategicVariant(
                name="military",
                goal={"expansion": 0.1, "military": 0.8},
                expected_agenda="military",
                expected_doctrine="military",
                expected_task_agents=["field_defense_executor"],
            ),
        ],
    )

    assert report.ok
    assert report.findings == []
    assert seen == [
        ("expansion", 777, "prefer_model", True),
        ("military", 777, "prefer_model", True),
    ]
    assert os.environ["CIVTEAM_FIXED_GOAL_JSON"] == "preserve-me"
    assert report.variants[0].task_agents != report.variants[1].task_agents


def test_strategic_divergence_benchmark_flags_expected_route_mismatch():
    def fake_runner(args):
        return {
            "ok": True,
            "errors": [],
            "turn_end": 8,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 2, "own_unit_count": 5},
            "interaction_summary": {
                "source_totals": {"tensor_policy": 5},
                "role_totals": {"engineer": 4},
            },
            "team_snapshot": {
                "government_plan": {"agenda": "interior", "doctrine": "diplomacy"},
                "tensor_task_board": {
                    "tasks": [{"tensor_agent": "settlement_executor"}]
                },
            },
        }

    report = run_strategic_divergence_benchmark(
        seed=777,
        max_turns=8,
        max_steps=50,
        runner=fake_runner,
        variants=[
            StrategicVariant(
                name="military",
                goal={"expansion": 0.1, "military": 0.8},
                expected_agenda="defense",
                expected_doctrine="military",
                expected_task_agents=["field_defense_executor"],
            ),
        ],
    )

    assert not report.ok
    assert "military_expected_agenda_mismatch" in report.findings
    assert "military_expected_doctrine_mismatch" in report.findings
    assert "military_expected_task_agents_missing" in report.findings


def test_strategic_divergence_benchmark_prefers_latest_council_over_stale_plan():
    def fake_runner(args):
        return {
            "ok": True,
            "errors": [],
            "turn_end": 20,
            "trace_path": args.trace_out,
            "last": {
                "own_city_count": 2,
                "own_unit_count": 5,
                "latest_council": {
                    "agenda_domain": "war",
                    "winner": {"doctrine": "military"},
                    "executor_handoffs": [
                        {"recipient": "military"},
                        {"recipient": "economy"},
                    ],
                },
            },
            "interaction_summary": {
                "source_totals": {"tensor_policy": 5},
                "role_totals": {"military": 4},
            },
            "team_snapshot": {
                "government_plan": {"agenda": "interior", "doctrine": "expansion"},
                "tensor_task_board": {
                    "tasks": [{"tensor_agent": "field_defense_executor"}]
                },
            },
        }

    report = run_strategic_divergence_benchmark(
        seed=777,
        max_turns=20,
        max_steps=120,
        runner=fake_runner,
        variants=[
            StrategicVariant(
                name="military",
                goal={"expansion": 0.1, "military": 0.8},
                expected_agenda="defense",
                expected_doctrine="military",
                expected_task_agents=["field_defense_executor"],
            ),
        ],
    )

    row = report.variants[0]
    assert row.agenda == "defense"
    assert row.doctrine == "military"
    assert row.council_executor_roles == ["economy", "military"]
    assert "military_expected_agenda_mismatch" not in report.findings
    assert "military_expected_doctrine_mismatch" not in report.findings


def test_strategic_divergence_benchmark_flags_non_divergent_runs():
    def fake_runner(args):
        return {
            "ok": True,
            "errors": [],
            "turn_end": 8,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 2, "own_unit_count": 5},
            "interaction_summary": {
                "source_totals": {"tensor_policy": 5},
                "role_totals": {"engineer": 4},
            },
            "team_snapshot": {
                "government_plan": {"agenda": "interior", "doctrine": "expansion"},
                "tensor_task_board": {
                    "tasks": [{"tensor_agent": "settlement_executor"}]
                },
            },
        }

    report = run_strategic_divergence_benchmark(
        seed=777,
        max_turns=8,
        max_steps=50,
        runner=fake_runner,
        variants=[
            StrategicVariant(name="expansion", goal={"expansion": 0.8, "military": 0.1}),
            StrategicVariant(name="military", goal={"expansion": 0.1, "military": 0.8}),
        ],
    )

    assert not report.ok
    assert "task_agents_did_not_diverge" in report.findings
    assert "government_agenda_did_not_diverge" in report.findings


def test_strategic_divergence_benchmark_delays_role_distribution_gate_until_horizon():
    def fake_runner(args):
        fixed_goal = json.loads(os.environ["CIVTEAM_FIXED_GOAL_JSON"])
        if fixed_goal["military"] > fixed_goal["expansion"]:
            agenda = doctrine = "military"
            tasks = ["field_defense_executor"]
        else:
            agenda = doctrine = "expansion"
            tasks = ["settlement_executor"]
        return {
            "ok": True,
            "errors": [],
            "turn_end": 8,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 2, "own_unit_count": 5},
            "interaction_summary": {
                "source_totals": {"tensor_policy": 5},
                "role_totals": {"engineer": 4},
            },
            "team_snapshot": {
                "government_plan": {"agenda": agenda, "doctrine": doctrine},
                "tensor_task_board": {
                    "tasks": [{"tensor_agent": task} for task in tasks]
                },
            },
        }

    report = run_strategic_divergence_benchmark(
        seed=777,
        max_turns=8,
        max_steps=50,
        runner=fake_runner,
        variants=[
            StrategicVariant(name="expansion", goal={"expansion": 0.8, "military": 0.1}),
            StrategicVariant(name="military", goal={"expansion": 0.1, "military": 0.8}),
        ],
    )

    assert report.ok
    assert "role_distribution_did_not_diverge" not in report.findings

    report = run_strategic_divergence_benchmark(
        seed=777,
        max_turns=20,
        max_steps=120,
        runner=fake_runner,
        variants=[
            StrategicVariant(name="expansion", goal={"expansion": 0.8, "military": 0.1}),
            StrategicVariant(name="military", goal={"expansion": 0.1, "military": 0.8}),
        ],
    )

    assert not report.ok
    assert "role_distribution_did_not_diverge" in report.findings


def test_strategic_divergence_benchmark_accepts_divergent_council_handoffs_when_task_board_converges():
    def fake_runner(args):
        fixed_goal = json.loads(os.environ["CIVTEAM_FIXED_GOAL_JSON"])
        military = fixed_goal["military"] > fixed_goal["expansion"]
        return {
            "ok": True,
            "errors": [],
            "turn_end": 20,
            "trace_path": args.trace_out,
            "last": {
                "own_city_count": 2,
                "own_unit_count": 5,
                "latest_council": {
                    "agenda_domain": "war" if military else "expansion",
                    "winner": {"doctrine": "military" if military else "expansion"},
                    "executor_handoffs": (
                        [{"recipient": "military"}, {"recipient": "economy"}]
                        if military else
                        [{"recipient": "engineer"}, {"recipient": "governor"}]
                    ),
                },
            },
            "interaction_summary": {
                "source_totals": {"tensor_policy": 5},
                "role_totals": {"engineer": 4},
            },
            "team_snapshot": {
                "government_plan": {"agenda": "interior", "doctrine": "expansion"},
                "tensor_task_board": {
                    "tasks": [
                        {"tensor_agent": "settlement_executor"},
                        {"tensor_agent": "field_defense_executor"},
                    ]
                },
            },
        }

    report = run_strategic_divergence_benchmark(
        seed=777,
        max_turns=20,
        max_steps=120,
        runner=fake_runner,
        variants=[
            StrategicVariant(
                name="expansion",
                goal={"expansion": 0.8, "military": 0.1},
                expected_agenda="interior",
                expected_doctrine="expansion",
            ),
            StrategicVariant(
                name="military",
                goal={"expansion": 0.1, "military": 0.8},
                expected_agenda="defense",
                expected_doctrine="military",
            ),
        ],
    )

    assert "task_agents_did_not_diverge" not in report.findings


def test_strategic_divergence_benchmark_flags_expansion_city_regression():
    def fake_runner(args):
        return {
            "ok": True,
            "errors": [],
            "turn_end": 20,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 1, "own_unit_count": 5},
            "interaction_summary": {
                "source_totals": {"tensor_policy": 5},
                "role_totals": {"engineer": 4},
            },
            "team_snapshot": {
                "government_plan": {"agenda": "interior", "doctrine": "expansion"},
                "tensor_task_board": {
                    "tasks": [{"tensor_agent": "settlement_executor"}]
                },
            },
        }

    report = run_strategic_divergence_benchmark(
        seed=777,
        max_turns=20,
        max_steps=120,
        runner=fake_runner,
        variants=[
            StrategicVariant(
                name="expansion",
                goal={"expansion": 0.8, "military": 0.1},
                expected_agenda="interior",
                expected_doctrine="expansion",
                expected_task_agents=["settlement_executor"],
            ),
        ],
    )

    assert not report.ok
    assert "expansion_city_count_below_min" in report.findings


def test_strategic_divergence_rescore_can_raise_existing_reports_to_third_city_gate(tmp_path):
    def write_report(name, city_count, doctrine):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({
            "ok": True,
            "errors": [],
            "turn_end": 20,
            "trace_path": str(path).replace(".json", ".jsonl"),
            "last": {
                "own_city_count": city_count,
                "own_unit_count": 5,
                "latest_council": {
                    "agenda_domain": "expansion" if doctrine == "expansion" else "war",
                    "winner": {"doctrine": doctrine},
                    "executor_handoffs": (
                        [{"recipient": "engineer"}, {"recipient": "governor"}]
                        if doctrine == "expansion" else
                        [{"recipient": "military"}, {"recipient": "economy"}]
                    ),
                },
            },
            "interaction_summary": {
                "source_totals": {"tensor_policy": 5},
                "role_totals": (
                    {"engineer": 4, "governor": 1}
                    if doctrine == "expansion" else
                    {"military": 4, "governor": 1}
                ),
            },
            "team_snapshot": {
                "government_plan": {
                    "agenda": "interior" if doctrine == "expansion" else "defense",
                    "doctrine": doctrine,
                },
                "tensor_task_board": {
                    "tasks": (
                        [
                            {"tensor_agent": "settlement_executor"},
                            {"tensor_agent": "city_growth_executor"},
                        ]
                        if doctrine == "expansion" else
                        [
                            {"tensor_agent": "field_defense_executor"},
                            {"tensor_agent": "city_defense_executor"},
                        ]
                    ),
                },
            },
        }), encoding="utf-8")
        return path

    expansion = write_report("expansion", 2, "expansion")
    military = write_report("military", 2, "military")

    permissive = rescore_strategic_divergence_reports(
        [expansion, military],
        max_turns=20,
        min_expansion_city_count=2,
    )
    strict = rescore_strategic_divergence_reports(
        [expansion, military],
        max_turns=20,
        min_expansion_city_count=3,
    )

    assert permissive.ok
    assert strict.ok is False
    assert "expansion_city_count_below_min" in strict.findings
