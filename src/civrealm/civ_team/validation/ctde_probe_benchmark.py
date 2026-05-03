"""Same-seed live benchmark for gated CTDE probe tensor policies."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from civrealm.civ_team.validation.live_multiciv import run_live_multiciv
from civrealm.civ_team.validation.parallel_summary import aggregate_reports


MODES = ("government_hybrid_untrained_tensor", "government_hybrid_ctde_probe")


def run_ctde_probe_benchmark(
    *,
    seeds: Iterable[int],
    civs: int = 4,
    max_turns: int = 10,
    max_steps: int = 120,
    out_dir: str = "traces/runs/live_multiciv",
    prefix: str = "ctde_probe_benchmark",
    model: str = "qwen3.5:0.8b",
    runner: Optional[Callable[[argparse.Namespace], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compare untrained tensor control against gated CTDE probe control."""
    runner = runner or run_live_multiciv
    os.environ.setdefault("CIVTEAM_OLLAMA_MODEL", model)
    os.environ.setdefault("CIVTEAM_OLLAMA_SWARM_MODEL", model)
    reports: List[Dict[str, Any]] = []
    errors: List[str] = []
    for index, seed in enumerate(list(seeds), start=1):
        for mode in MODES:
            args = _args(
                mode, int(seed), len(reports) + 1,
                civs, max_turns, max_steps, out_dir, prefix,
            )
            try:
                reports.append(runner(args))
            except Exception as exc:
                errors.append(f"{mode} seed={seed}: {exc!r}")
                reports.append(_error_report(args, exc))
    aggregate = aggregate_reports(reports)
    comparison = _comparison(reports)
    gate = _promotion_gate(aggregate, comparison, errors)
    return {
        "type": "ctde_probe_live_benchmark",
        "config": {"seeds": list(seeds), "modes": list(MODES), "civs": civs,
                   "max_turns": max_turns, "max_steps": max_steps,
                   "model": model, "prefix": prefix},
        "ok": gate["ok"],
        "errors": errors,
        "gate": gate,
        "comparison": comparison,
        "aggregate": aggregate["aggregate"],
        "rows": aggregate["rows"],
    }


def _args(mode: str, seed: int, index: int, civs: int, max_turns: int,
          max_steps: int, out_dir: str, prefix: str) -> argparse.Namespace:
    out_dir_path = Path(out_dir)
    stem = f"{prefix}_{mode}_seed{seed}_{max_turns}t"
    return argparse.Namespace(
        mode=mode,
        civs=civs,
        maxplayers=10,
        max_turns=max_turns,
        max_steps=max_steps,
        client_port=None,
        username=f"ctdeprobe{index}",
        seed=seed,
        print_every=25,
        server_timeout=45,
        begin_turn_timeout=60,
        wait_for_timeout=60,
        model_action_only=True,
        fail_on_silent_fallback=True,
        source_policy="model_only",
        llm_every_step=False,
        sync_strategist=True,
        strategist_replan_every=1,
        strategist_turn_cache=False,
        llm_turn_cache=True,
        allow_action_source=None,
        trace_out=str(out_dir_path / f"{stem}_actions.jsonl"),
        growth_trace_out=str(out_dir_path / f"{stem}_steps.jsonl"),
        thought_log_out=None,
        llm_only_log_out=str(out_dir_path / f"{stem}_llm_only.jsonl"),
        print_thoughts=False,
        out=str(out_dir_path / f"{stem}.json"),
    )


def _error_report(args: argparse.Namespace, exc: Exception) -> Dict[str, Any]:
    return {
        "mode": args.mode, "seed": args.seed, "ok": False,
        "errors": [repr(exc)], "turn_end": 0, "steps": 0,
        "trace_path": args.trace_out,
        "last": {"own_city_count": 0, "own_unit_count": 0, "players": []},
        "interaction_summary": {"source_totals": {}, "role_totals": {}},
    }


def _comparison(reports: List[Mapping[str, Any]]) -> Dict[str, Any]:
    by_seed: Dict[int, Dict[str, Mapping[str, Any]]] = {}
    for report in reports:
        by_seed.setdefault(int(report.get("seed", 0) or 0), {})[
            str(report.get("mode"))
        ] = report
    pairs = []
    for seed, rows in sorted(by_seed.items()):
        base = rows.get(MODES[0], {})
        probe = rows.get(MODES[1], {})
        pairs.append({
            "seed": seed,
            "city_delta": _city_count(probe) - _city_count(base),
            "unit_delta": _unit_count(probe) - _unit_count(base),
            "ctde_ok": bool(probe.get("ok")),
            "untrained_ok": bool(base.get("ok")),
            "ctde_loaded_roles": _metric(probe, "checkpoint.ctde_probe.loaded_roles"),
            "ctde_tensor_actions": _source(probe, "tensor_policy"),
            "untrained_tensor_actions": _source(base, "tensor_policy"),
        })
    return {
        "pairs": pairs,
        "mean_city_delta": mean([row["city_delta"] for row in pairs]) if pairs else 0.0,
        "mean_unit_delta": mean([row["unit_delta"] for row in pairs]) if pairs else 0.0,
    }


def _promotion_gate(aggregate: Mapping[str, Any],
                    comparison: Mapping[str, Any],
                    errors: List[str]) -> Dict[str, Any]:
    findings: List[str] = []
    if errors:
        findings.append("run_errors")
    mode_summary = aggregate.get("aggregate", {}) if isinstance(aggregate, Mapping) else {}
    for mode in MODES:
        summary = mode_summary.get(mode, {})
        if summary.get("ok_runs", 0) != summary.get("runs", 0):
            findings.append(f"{mode}.failed_runs")
    for pair in comparison.get("pairs", []):
        if float(pair.get("ctde_loaded_roles", 0.0)) < 2.0:
            findings.append(f"seed{pair.get('seed')}.ctde_roles_not_loaded")
    if float(comparison.get("mean_city_delta", 0.0)) <= 0.0:
        findings.append("no_positive_mean_city_delta")
    return {"ok": not findings, "findings": findings}


def _city_count(report: Mapping[str, Any]) -> int:
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    return int(last.get("own_city_count", 0) or 0)


def _unit_count(report: Mapping[str, Any]) -> int:
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    return int(last.get("own_unit_count", 0) or 0)


def _source(report: Mapping[str, Any], source: str) -> float:
    summary = report.get("interaction_summary")
    sources = summary.get("source_totals", {}) if isinstance(summary, Mapping) else {}
    return float(sources.get(source, 0.0) or 0.0)


def _metric(report: Mapping[str, Any], key: str) -> float:
    snapshot = report.get("team_snapshot")
    metrics = snapshot.get("metrics", {}) if isinstance(snapshot, Mapping) else {}
    return float(metrics.get(key, 0.0) or 0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", action="append", type=int, dest="seeds", default=None)
    parser.add_argument("--civs", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--model", default="qwen3.5:0.8b")
    parser.add_argument("--out-dir", default="traces/runs/live_multiciv")
    parser.add_argument("--prefix", default="ctde_probe_benchmark")
    parser.add_argument("--out", default="traces/diagnostics/ctde_probe_benchmark.json")
    args = parser.parse_args()
    report = run_ctde_probe_benchmark(
        seeds=args.seeds or [616, 717, 818], civs=args.civs,
        max_turns=args.max_turns, max_steps=args.max_steps,
        out_dir=args.out_dir, prefix=args.prefix, model=args.model)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
