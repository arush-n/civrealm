import json
import os
import sys
from types import SimpleNamespace
from argparse import Namespace

import civrealm.civ_team.validation.stage2_bc_benchmark as stage2_module
from civrealm.civ_team.validation.parallel_benchmark import (
    ParallelBenchmarkConfig,
    build_run_specs,
    run_parallel_specs,
)
from civrealm.civ_team.validation.parallel_summary import aggregate_reports
from civrealm.civ_team.validation.ctde_probe_benchmark import run_ctde_probe_benchmark
from civrealm.civ_team.validation.stage2_bc_benchmark import run_stage2_bc_benchmark
from civrealm.civ_team.validation.third_city_timing import analyze_third_city


def test_parallel_benchmark_specs_use_model_only_for_model_modes():
    specs = build_run_specs(ParallelBenchmarkConfig(
        modes=["heuristic", "government_hybrid"],
        seeds=[7],
        max_steps=12,
        prefix="smoke",
    ))

    heuristic, government = specs

    assert heuristic.mode == "heuristic"
    assert heuristic.model_action_only is False
    assert heuristic.source_policy == "bootstrap"
    assert heuristic.thought_log_out is None
    assert government.mode == "government_hybrid"
    assert government.model_action_only is True
    assert government.source_policy == "model_only"
    assert government.llm_every_step is True
    assert government.thought_log_out.endswith("smoke_government_hybrid_seed7_12step_thoughts.jsonl")
    assert government.llm_only_log_out.endswith("smoke_government_hybrid_seed7_12step_llm_only.jsonl")


def test_parallel_benchmark_sequential_runner_and_aggregate():
    specs = build_run_specs(ParallelBenchmarkConfig(
        modes=["heuristic", "bc_executor"],
        seeds=[11],
        max_steps=5,
        prefix="unit",
    ))
    seen = []

    def fake_runner(args: Namespace):
        seen.append((args.mode, args.seed, args.model_action_only))
        source = "tensor_policy" if args.model_action_only else "heuristic"
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 2,
            "steps": 6,
            "trace_path": args.trace_out,
            "last": {
                "own_city_count": 2,
                "own_unit_count": 3,
                "players": [{"score": 2}],
            },
            "interaction_summary": {
                "source_totals": {source: 4},
                "role_totals": {"engineer": 3, "governor": 1},
            },
        }

    reports = run_parallel_specs(
        specs,
        parallelism=1,
        use_ray=False,
        runner=fake_runner,
    )
    aggregate = aggregate_reports(reports)

    assert seen == [
        ("heuristic", 11, False),
        ("bc_executor", 11, True),
    ]
    assert aggregate["aggregate"]["heuristic"]["mean_city_count"] == 2
    assert aggregate["aggregate"]["bc_executor"]["source_totals"] == {
        "tensor_policy": 4.0,
    }


def test_ctde_probe_benchmark_pairs_same_seed_modes():
    def fake_runner(args: Namespace):
        ctde = args.mode == "government_hybrid_ctde_probe"
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": args.max_turns,
            "steps": args.max_steps,
            "trace_path": args.trace_out,
            "last": {
                "own_city_count": 2 if ctde else 1,
                "own_unit_count": 4,
                "players": [{"score": 4}],
            },
            "interaction_summary": {
                "source_totals": {"tensor_policy": 5},
                "role_totals": {"engineer": 4},
            },
            "team_snapshot": {
                "metrics": {
                    "checkpoint.ctde_probe.loaded_roles": 2.0 if ctde else 0.0
                }
            },
        }

    report = run_ctde_probe_benchmark(
        seeds=[616],
        max_turns=4,
        max_steps=20,
        runner=fake_runner,
    )

    assert report["ok"] is True
    assert report["comparison"]["mean_city_delta"] == 1
    assert report["comparison"]["pairs"][0]["ctde_loaded_roles"] == 2.0


def test_stage2_bc_benchmark_pairs_checkpoints_and_restores_env(monkeypatch):
    monkeypatch.setenv("CIVTEAM_BC_EXECUTOR_CKPT", "original.pt")
    seen = []

    def fake_runner(args: Namespace):
        ckpt = os.environ["CIVTEAM_BC_EXECUTOR_CKPT"]
        candidate = ckpt == "candidate.pt"
        seen.append((args.seed, ckpt, args.trace_out))
        assert args.compact_growth_trace is True
        city_count = 4 if candidate else 3
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": args.max_turns,
            "steps": args.max_steps,
            "trace_path": args.trace_out,
            "last": {
                "own_city_count": city_count,
                "own_unit_count": 5,
                "players": [{"score": city_count}],
            },
            "per_turn": [
                {"turn": 1, "own_city_count": 1, "own_unit_count": 2},
                {"turn": 12, "own_city_count": 3, "own_unit_count": 5},
                {"turn": 20, "own_city_count": city_count, "own_unit_count": 5},
            ],
            "game_results": {"score": {"wonders": 1 if candidate else 0}},
            "interaction_summary": {
                "source_totals": {"tensor_policy": 8},
                "role_totals": {"engineer": 5, "governor": 3},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=20,
        max_steps=80,
        runner=fake_runner,
    )

    assert os.environ["CIVTEAM_BC_EXECUTOR_CKPT"] == "original.pt"
    assert [row[1] for row in seen] == ["baseline.pt", "candidate.pt"]
    assert report["ok"] is True
    assert report["comparison"]["mean_city_delta"] == 1
    assert report["comparison"]["mean_wonder_delta"] == 1
    assert report["comparison"]["pairs"][0]["candidate"]["fourth_city_turn"] == 20
    assert report["comparison"]["pairs"][0]["candidate"]["checkpoint_loaded"] == 1.0


def test_stage2_bc_benchmark_can_assign_deterministic_ports(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)
    ports = []

    def fake_runner(args: Namespace):
        ports.append(args.client_port)
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 3,
            "steps": 8,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 3, "own_unit_count": 4},
            "per_turn": [{"turn": 3, "own_city_count": 3}],
            "interaction_summary": {
                "source_totals": {"tensor_policy": 4},
                "role_totals": {"engineer": 3, "governor": 1},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616, 717],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=3,
        max_steps=8,
        runner=fake_runner,
        client_port_base=6300,
    )

    assert ports == [6300, 6301, 6302, 6303]
    assert report["config"]["client_port_base"] == 6300


def test_stage2_bc_benchmark_can_run_candidate_only_diagnostic(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)
    seen = []

    def fake_runner(args: Namespace):
        seen.append((os.environ["CIVTEAM_BC_EXECUTOR_CKPT"], args.client_port))
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 3,
            "steps": 8,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 4, "own_unit_count": 4},
            "per_turn": [{"turn": 3, "own_city_count": 4}],
            "interaction_summary": {
                "source_totals": {"tensor_policy": 4},
                "role_totals": {"engineer": 3, "governor": 1},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=3,
        max_steps=8,
        runner=fake_runner,
        client_port_base=6300,
        variant="candidate",
    )

    assert seen == [("candidate.pt", 6300)]
    assert [row["variant"] for row in report["rows"]] == ["candidate"]
    assert report["config"]["variant"] == "candidate"
    assert report["ok"] is True
    assert report["gate"]["findings"] == []


def test_stage2_bc_benchmark_reports_post_third_city_pipeline_signals(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)

    def fake_runner(args: Namespace):
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 22,
            "steps": 32,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 4, "own_unit_count": 4},
            "per_turn": [
                {"turn": 16, "own_city_count": 3},
                {"turn": 20, "own_city_count": 3},
                {"turn": 22, "own_city_count": 4},
            ],
            "interaction_summary": {
                "source_totals": {"tensor_policy": 6},
                "role_totals": {"engineer": 3, "governor": 3},
            },
            "team_snapshot": {
                "metrics": {
                    "checkpoint.bc_executor.loaded": 1.0,
                    "governor.safety_abstain.preserve_current_queue": 2.0,
                    "tensor.route_alignment_repaired.settlement_executor": 1.0,
                },
                "trace": [
                    {
                        "turn": 16,
                        "action": {
                            "ctrl_type": "city",
                            "actor_id": 135,
                            "action_name": "produce Settlers",
                        },
                    },
                    {
                        "turn": 20,
                        "action": {
                            "ctrl_type": "city",
                            "actor_id": 135,
                            "action_name": "city buy production",
                        },
                    },
                ],
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=22,
        max_steps=80,
        runner=fake_runner,
        variant="candidate",
    )

    row = report["rows"][0]
    assert row["post_third_settler_queue_turn"] == 16
    assert row["post_third_settler_buy_turn"] == 20
    assert row["queue_preservation_count"] == 2.0
    assert row["settlement_route_repair_count"] == 1.0


def test_stage2_bc_benchmark_uses_trace_timing_for_same_turn_queue(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)

    def fake_runner(args: Namespace):
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 30,
            "steps": 90,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 4, "own_unit_count": 3},
            "per_turn": [
                {"turn": 16, "own_city_count": 2},
                {"turn": 17, "own_city_count": 3},
                {"turn": 26, "own_city_count": 4},
            ],
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0},
                "trace": [
                    {
                        "turn": 18,
                        "action": {
                            "ctrl_type": "city",
                            "actor_id": 135,
                            "action_name": "produce Settlers",
                        },
                    },
                    {
                        "turn": 16,
                        "action": {
                            "ctrl_type": "city",
                            "actor_id": 135,
                            "action_name": "produce Settlers",
                        },
                        "stage2_settler_timing": {
                            "third_city_turn": 16,
                            "queue_turn": 16,
                            "queue_city_id": "135",
                            "size_at_queue": 1.0,
                            "complete_turn": 24,
                            "fourth_city_turn": 26,
                        },
                        "stage2_metrics": {
                            "stage2.city3.size_at_queue": 1.0,
                            "stage2.settler.queue_turn": 16.0,
                            "stage2.settler.queue_to_complete_turns": 8.0,
                            "stage2.settler.queue_to_fourth_city_turns": 10.0,
                            "stage2.settler.complete_to_fourth_city_turns": 2.0,
                        },
                    }
                ],
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=30,
        max_steps=120,
        runner=fake_runner,
        variant="candidate",
    )

    row = report["rows"][0]
    assert row["third_city_turn"] == 16
    assert row["fourth_city_turn"] == 26
    assert row["post_third_settler_queue_turn"] == 16
    assert row["city3_size_at_settler_queue"] == 1.0
    assert row["settler_queue_to_complete_turns"] == 8.0
    assert row["settler_queue_to_fourth_city_turns"] == 10.0
    assert row["settler_complete_to_fourth_city_turns"] == 2.0


def test_stage2_bc_benchmark_computes_latency_from_timing_without_metrics(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)

    def fake_runner(args: Namespace):
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 30,
            "steps": 90,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 4, "own_unit_count": 3},
            "per_turn": [{"turn": 30, "own_city_count": 4}],
            "interaction_summary": {"source_totals": {"tensor_policy": 6}},
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0},
                "trace": [
                    {
                        "turn": 26,
                        "action": {
                            "ctrl_type": "unit",
                            "actor_id": 142,
                            "action_name": "build city",
                        },
                        "stage2_settler_timing": {
                            "third_city_turn": 16,
                            "queue_turn": 16,
                            "size_at_queue": 1.0,
                            "complete_turn": 24,
                            "fourth_city_turn": 26,
                        },
                    }
                ],
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=30,
        max_steps=120,
        runner=fake_runner,
        variant="candidate",
    )

    row = report["rows"][0]
    assert row["third_city_turn"] == 16
    assert row["fourth_city_turn"] == 26
    assert row["post_third_settler_queue_turn"] == 16
    assert row["city3_size_at_settler_queue"] == 1.0
    assert row["settler_queue_to_complete_turns"] == 8.0
    assert row["settler_queue_to_fourth_city_turns"] == 10.0
    assert row["settler_complete_to_fourth_city_turns"] == 2.0


def test_stage2_bc_benchmark_reads_stage2_metrics_from_trace_path(monkeypatch, tmp_path):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)

    def fake_runner(args: Namespace):
        trace = tmp_path / "candidate_trace.jsonl"
        trace.write_text(
            json.dumps({
                "turn": 29,
                "action": {"ctrl_type": "unit", "actor_id": 142, "action_name": "move West"},
                "stage2_settler_timing": {
                    "third_city_turn": 16,
                    "queue_turn": 16,
                    "size_at_queue": 1.0,
                    "complete_turn": 24,
                    "fourth_city_turn": 26,
                },
                "stage2_metrics": {
                    "stage2.city3.size_at_queue": 1.0,
                    "stage2.settler.queue_turn": 16.0,
                    "stage2.settler.queue_to_complete_turns": 8.0,
                    "stage2.settler.queue_to_fourth_city_turns": 10.0,
                    "stage2.settler.complete_to_fourth_city_turns": 2.0,
                },
            }) + "\n",
            encoding="utf-8",
        )
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 30,
            "steps": 90,
            "trace_path": str(trace),
            "last": {"own_city_count": 4, "own_unit_count": 3},
            "per_turn": [{"turn": 30, "own_city_count": 4}],
            "interaction_summary": {"source_totals": {"tensor_policy": 6}},
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0},
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=30,
        max_steps=120,
        runner=fake_runner,
        variant="candidate",
    )

    row = report["rows"][0]
    assert row["third_city_turn"] == 16
    assert row["fourth_city_turn"] == 26
    assert row["post_third_settler_queue_turn"] == 16
    assert row["settler_queue_to_complete_turns"] == 8.0


def test_stage2_bc_benchmark_reserves_live_ports_through_allocator(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)
    reserved = []
    seen_ports = []

    class FakePorts:
        @staticmethod
        def get(port, timeout_sec=None):
            reserved.append((port, timeout_sec))
            return int(port) + 100

    def fake_live_runner(args: Namespace):
        seen_ports.append(args.client_port)
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 3,
            "steps": 8,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 3, "own_unit_count": 4},
            "per_turn": [{"turn": 3, "own_city_count": 3}],
            "interaction_summary": {
                "source_totals": {"tensor_policy": 4},
                "role_totals": {"engineer": 3, "governor": 1},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    monkeypatch.setitem(
        sys.modules,
        "civrealm.freeciv.utils.port_utils",
        SimpleNamespace(Ports=FakePorts),
    )
    monkeypatch.setattr(stage2_module, "run_live_multiciv", fake_live_runner)

    stage2_module.run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=3,
        max_steps=8,
        client_port_base=6300,
    )

    assert reserved == [(6300, 5.0), (6301, 5.0)]
    assert seen_ports == [6400, 6401]


def test_stage2_bc_benchmark_retries_pre_observation_reset_failure(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)
    calls = []

    def fake_runner(args: Namespace):
        ckpt = os.environ["CIVTEAM_BC_EXECUTOR_CKPT"]
        calls.append((ckpt, args.client_port))
        if len(calls) == 1:
            raise RuntimeError("ServerTimeoutException during reset")
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 3,
            "steps": 8,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 3, "own_unit_count": 4},
            "per_turn": [{"turn": 3, "own_city_count": 3}],
            "interaction_summary": {
                "source_totals": {"tensor_policy": 4},
                "role_totals": {"engineer": 3, "governor": 1},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=3,
        max_steps=8,
        runner=fake_runner,
        client_port_base=6300,
        reset_retries=1,
    )

    assert calls == [
        ("baseline.pt", 6300),
        ("baseline.pt", 6301),
        ("candidate.pt", 6302),
    ]
    assert "pre-observation reset failure; retrying" in report["errors"][0]
    assert report["rows"][0]["variant"] == "baseline"
    assert report["rows"][0]["ok"] is True
    assert report["rows"][1]["variant"] == "candidate"


def test_stage2_bc_benchmark_rejects_fifth_city_timing_regression(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)

    def fake_runner(args: Namespace):
        ckpt = os.environ["CIVTEAM_BC_EXECUTOR_CKPT"]
        candidate = ckpt == "candidate.pt"
        fifth_turn = 40 if candidate else 37
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": args.max_turns,
            "steps": args.max_steps,
            "trace_path": args.trace_out,
            "last": {
                "own_city_count": 5,
                "own_unit_count": 5,
                "players": [{"score": 5}],
            },
            "per_turn": [
                {"turn": 16, "own_city_count": 3},
                {"turn": 32, "own_city_count": 4},
                {"turn": fifth_turn, "own_city_count": 5},
            ],
            "game_results": {"score": {"wonders": 0}},
            "interaction_summary": {
                "source_totals": {"tensor_policy": 8},
                "role_totals": {"engineer": 5, "governor": 3},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[818],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=40,
        max_steps=220,
        runner=fake_runner,
    )

    pair = report["comparison"]["pairs"][0]
    assert pair["baseline"]["fifth_city_turn"] == 37
    assert pair["candidate"]["fifth_city_turn"] == 40
    assert report["ok"] is False
    assert "seed818.fifth_city_turn_regression" in report["gate"]["findings"]


def test_stage2_bc_benchmark_requires_candidate_fourth_city_seed(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)

    def fake_runner(args: Namespace):
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": args.max_turns,
            "steps": args.max_steps,
            "trace_path": args.trace_out,
            "last": {
                "own_city_count": 3,
                "own_unit_count": 5,
                "players": [{"score": 3}],
            },
            "per_turn": [
                {"turn": 12, "own_city_count": 3},
                {"turn": 20, "own_city_count": 3},
            ],
            "interaction_summary": {
                "source_totals": {"tensor_policy": 8},
                "role_totals": {"engineer": 5, "governor": 3},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=20,
        max_steps=80,
        runner=fake_runner,
    )

    assert report["ok"] is False
    assert "candidate_fourth_city_seeds_0_below_1" in report["gate"]["findings"]


def test_stage2_bc_benchmark_rejects_third_city_regression(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)

    def fake_runner(args: Namespace):
        candidate = os.environ["CIVTEAM_BC_EXECUTOR_CKPT"] == "candidate.pt"
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": args.max_turns,
            "steps": args.max_steps,
            "trace_path": args.trace_out,
            "last": {
                "own_city_count": 4,
                "own_unit_count": 5,
                "players": [{"score": 4}],
            },
            "per_turn": [
                {"turn": 12 if not candidate else 16, "own_city_count": 3},
                {"turn": 20, "own_city_count": 4},
            ],
            "interaction_summary": {
                "source_totals": {"tensor_policy": 8},
                "role_totals": {"engineer": 5, "governor": 3},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=20,
        max_steps=80,
        runner=fake_runner,
        max_third_city_regression_turns=2,
    )

    assert report["ok"] is False
    assert "seed616.third_city_turn_regression" in report["gate"]["findings"]


def test_stage2_bc_benchmark_reads_wonders_from_scorelog_summary(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)

    def fake_runner(args: Namespace):
        candidate = os.environ["CIVTEAM_BC_EXECUTOR_CKPT"] == "candidate.pt"
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": args.max_turns,
            "steps": args.max_steps,
            "trace_path": args.trace_out,
            "last": {
                "my_player_id": 0,
                "own_city_count": 4,
                "own_unit_count": 5,
                "players": [{"score": 4}],
            },
            "per_turn": [
                {"turn": 12, "own_city_count": 3},
                {"turn": 20, "own_city_count": 4},
            ],
            "scorelog_summary": {
                "available": True,
                "players": [
                    {
                        "player_id": 0,
                        "wonders": {
                            "last": 1 if candidate else 0,
                            "first_positive_turn": 33 if candidate else None,
                        },
                    }
                ],
            },
            "interaction_summary": {
                "source_totals": {"tensor_policy": 8},
                "role_totals": {"engineer": 5, "governor": 3},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=40,
        max_steps=160,
        runner=fake_runner,
    )

    candidate = report["comparison"]["pairs"][0]["candidate"]
    assert candidate["wonder_count"] == 1
    assert candidate["first_wonder_turn"] == 33
    assert report["comparison"]["candidate_wonder_seeds"] == 1


def test_stage2_bc_benchmark_rejects_unloaded_baseline(monkeypatch):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)

    def fake_runner(args: Namespace):
        ckpt = os.environ["CIVTEAM_BC_EXECUTOR_CKPT"]
        candidate = ckpt == "candidate.pt"
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": args.max_turns,
            "steps": args.max_steps,
            "trace_path": args.trace_out,
            "last": {
                "own_city_count": 3,
                "own_unit_count": 5,
                "players": [{"score": 3}],
            },
            "per_turn": [{"turn": 12, "own_city_count": 3, "wonders": 0}],
            "game_results": {"score": {"wonders": 0}},
            "interaction_summary": {
                "source_totals": {"tensor_policy": 8},
                "role_totals": {"engineer": 5, "governor": 3},
            },
            "team_snapshot": {
                "metrics": {
                    "checkpoint.bc_executor.loaded": 1.0 if candidate else 0.0
                }
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="missing-baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=20,
        max_steps=80,
        runner=fake_runner,
    )

    assert report["ok"] is False
    assert "seed616.baseline_checkpoint_not_loaded" in report["gate"]["findings"]


def test_stage2_bc_benchmark_preserves_partial_growth_on_timeout(monkeypatch, tmp_path):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)

    def fake_runner(args: Namespace):
        if os.environ["CIVTEAM_BC_EXECUTOR_CKPT"] == "candidate.pt":
            path = tmp_path / "runs" / "candidate_steps.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            args.growth_trace_out = str(path)
            rows = [
                {"step": 0, "turn": 1, "own_city_count": 1, "own_unit_count": 2},
                {
                    "step": 4,
                    "turn": 2,
                    "own_city_count": 2,
                    "own_unit_count": 3,
                    "source_counts": {"tensor_policy": 3},
                    "role_counts": {"engineer": 2, "governor": 1},
                },
            ]
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            raise TimeoutError("candidate stuck")
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 3,
            "steps": 8,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 2, "own_unit_count": 3},
            "per_turn": [{"turn": 3, "own_city_count": 2}],
            "interaction_summary": {
                "source_totals": {"tensor_policy": 4},
                "role_totals": {"engineer": 4},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=3,
        max_steps=8,
        out_dir=str(tmp_path / "runs"),
        runner=fake_runner,
    )

    candidate = report["rows"][1]
    assert report["ok"] is False
    assert candidate["timed_out"] is True
    assert candidate["partial_growth_rows"] == 2
    assert candidate["own_city_count"] == 2
    assert candidate["source_totals"] == {"tensor_policy": 3}
    assert candidate["action_summary"]["env_steps"] == 1
    assert candidate["action_summary"]["null_actions"] == 1
    assert "run_errors" in report["gate"]["findings"]


def test_stage2_bc_benchmark_recovers_report_written_before_timeout(tmp_path):
    out = tmp_path / "complete.json"
    out.write_text(
        json.dumps({
            "mode": "government_hybrid",
            "seed": 616,
            "ok": True,
            "turn_end": 20,
            "steps": 31,
            "last": {"own_city_count": 3, "own_unit_count": 3},
            "per_turn": [{"turn": 16, "own_city_count": 3}],
            "interaction_summary": {
                "source_totals": {"tensor_policy": 11},
                "role_totals": {"engineer": 7, "governor": 4},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }),
        encoding="utf-8",
    )
    args = Namespace(
        out=str(out),
        growth_trace_out=str(tmp_path / "steps.jsonl"),
        trace_out=str(tmp_path / "actions.jsonl"),
        heartbeat_out=str(tmp_path / "heartbeat.jsonl"),
    )

    report = stage2_module._report_from_failed_run(
        args,
        "candidate",
        "candidate.pt",
        TimeoutError("cleanup thread did not exit"),
    )

    assert report["stage2_variant"] == "candidate"
    assert report["checkpoint"] == "candidate.pt"
    assert report["post_report_process_timeout"] is True
    assert report["last"]["own_city_count"] == 3


def test_stage2_bc_benchmark_collects_candidate_after_baseline_timeout(monkeypatch, tmp_path):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)
    calls = []

    def fake_runner(args: Namespace):
        ckpt = os.environ["CIVTEAM_BC_EXECUTOR_CKPT"]
        calls.append(ckpt)
        if ckpt == "baseline.pt":
            path = tmp_path / "runs" / "baseline_steps.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            args.growth_trace_out = str(path)
            path.write_text(json.dumps({
                "step": 7,
                "turn": 3,
                "own_city_count": 2,
                "own_unit_count": 3,
                "source_counts": {"tensor_policy": 2},
                "role_counts": {"engineer": 2},
            }) + "\n", encoding="utf-8")
            raise TimeoutError("baseline stuck")
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 3,
            "steps": 8,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 3, "own_unit_count": 4},
            "per_turn": [{"turn": 3, "own_city_count": 3}],
            "interaction_summary": {
                "source_totals": {"tensor_policy": 4},
                "role_totals": {"engineer": 3, "governor": 1},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616, 717],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=3,
        max_steps=8,
        out_dir=str(tmp_path / "runs"),
        runner=fake_runner,
    )

    assert calls == ["baseline.pt", "candidate.pt", "baseline.pt", "candidate.pt"]
    assert report["rows"][0]["timed_out"] is True
    assert report["rows"][0]["checkpoint_loaded"] == 1.0
    assert report["rows"][1]["skipped"] is False
    assert report["rows"][1]["own_city_count"] == 3
    assert "run_errors" in report["gate"]["findings"]
    assert "seed616.baseline_failed" in report["gate"]["findings"]


def test_stage2_bc_benchmark_can_stop_after_baseline_timeout(monkeypatch, tmp_path):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)
    calls = []

    def fake_runner(args: Namespace):
        calls.append(os.environ["CIVTEAM_BC_EXECUTOR_CKPT"])
        path = tmp_path / "runs" / "baseline_steps.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        args.growth_trace_out = str(path)
        path.write_text(json.dumps({
            "step": 7,
            "turn": 3,
            "own_city_count": 2,
            "own_unit_count": 3,
            "source_counts": {"tensor_policy": 2},
            "role_counts": {"engineer": 2},
        }) + "\n", encoding="utf-8")
        raise TimeoutError("baseline stuck")

    report = run_stage2_bc_benchmark(
        seeds=[616, 717],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=3,
        max_steps=8,
        out_dir=str(tmp_path / "runs"),
        runner=fake_runner,
        continue_after_timeout=False,
    )

    assert calls == ["baseline.pt"]
    assert report["rows"][0]["timed_out"] is True
    assert report["rows"][1]["skipped"] is True


def test_stage2_bc_benchmark_collects_candidate_after_strict_baseline_failure(
    monkeypatch,
    tmp_path,
):
    monkeypatch.delenv("CIVTEAM_BC_EXECUTOR_CKPT", raising=False)
    calls = []

    def fake_runner(args: Namespace):
        ckpt = os.environ["CIVTEAM_BC_EXECUTOR_CKPT"]
        calls.append(ckpt)
        candidate = ckpt == "candidate.pt"
        if not candidate:
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as handle:
                json.dump({
                    "mode": args.mode,
                    "seed": args.seed,
                    "ok": False,
                    "errors": ["invalid LLM fallback occurred 1 time(s)"],
                    "turn_end": 15,
                    "steps": 80,
                    "trace_path": args.trace_out,
                    "growth_trace_path": args.growth_trace_out,
                    "last": {"own_city_count": 3, "own_unit_count": 5},
                    "per_turn": [{"turn": 15, "own_city_count": 3}],
                    "interaction_summary": {
                        "source_totals": {"tensor_policy": 8},
                        "role_totals": {"engineer": 5, "governor": 3},
                    },
                    "team_snapshot": {
                        "metrics": {"checkpoint.bc_executor.loaded": 1.0}
                    },
                }, handle)
            raise RuntimeError("invalid LLM fallback occurred 1 time(s)")
        return {
            "mode": args.mode,
            "seed": args.seed,
            "ok": True,
            "turn_end": 16,
            "steps": 80,
            "trace_path": args.trace_out,
            "last": {"own_city_count": 4, "own_unit_count": 6},
            "per_turn": [
                {"turn": 12, "own_city_count": 3},
                {"turn": 16, "own_city_count": 4},
            ],
            "game_results": {"score": {"wonders": 0}},
            "interaction_summary": {
                "source_totals": {"tensor_policy": 10},
                "role_totals": {"engineer": 6, "governor": 4},
            },
            "team_snapshot": {
                "metrics": {"checkpoint.bc_executor.loaded": 1.0}
            },
        }

    report = run_stage2_bc_benchmark(
        seeds=[616],
        baseline_ckpt="baseline.pt",
        candidate_ckpt="candidate.pt",
        max_turns=20,
        max_steps=80,
        out_dir=str(tmp_path / "runs"),
        runner=fake_runner,
    )

    assert calls == ["baseline.pt", "candidate.pt"]
    assert report["ok"] is False
    assert report["rows"][0]["ok"] is False
    assert report["rows"][0]["skipped"] is False
    assert report["rows"][1]["ok"] is True
    assert report["rows"][1]["skipped"] is False
    assert report["comparison"]["pairs"][0]["candidate"]["own_city_count"] == 4
    assert "run_errors" in report["gate"]["findings"]
    assert "seed616.baseline_failed" in report["gate"]["findings"]
    assert "seed616.candidate_failed" not in report["gate"]["findings"]


def test_third_city_timing_analyzes_growth_reports(tmp_path):
    report_path = tmp_path / "growth.json"
    report_path.write_text(
        """{
          "mode": "heuristic",
          "seed": 7,
          "ok": true,
          "turn_end": 20,
          "steps": 80,
          "per_turn": [
            {"turn": 1, "step": 0, "own_city_count": 1, "own_unit_count": 2},
            {"turn": 8, "step": 30, "own_city_count": 2, "own_unit_count": 5},
            {"turn": 14, "step": 55, "own_city_count": 3, "own_unit_count": 7}
          ]
        }""",
        encoding="utf-8",
    )

    report = analyze_third_city([report_path])

    assert report["ok"] is True
    assert report["rows"][0]["third_city_turn"] == 14
    assert report["aggregate"]["heuristic"]["reach_rate"] == 1.0
