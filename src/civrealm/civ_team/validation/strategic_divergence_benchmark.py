"""Same-seed live benchmark for strategic-goal divergence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from civrealm.civ_team.validation.live_multiciv import run_live_multiciv
from civrealm.civ_team.validation.strategic_divergence_config import (
    StrategicDivergenceReport,
    StrategicVariant,
    StrategicVariantResult,
    default_variants,
    fixed_goal_env,
    live_args_for_variant,
)


def run_strategic_divergence_benchmark(
    *,
    mode: str = "government_hybrid",
    seed: int = 410,
    variants: Optional[Iterable[StrategicVariant]] = None,
    max_turns: int = 25,
    max_steps: int = 340,
    civs: int = 4,
    out_dir: str = "traces/runs/live_multiciv",
    prefix: str = "strategic_divergence",
    min_expansion_city_count: int = 2,
    city_gate_turn: int = 20,
    role_divergence_gate_turn: int = 20,
    runner: Callable[[argparse.Namespace], Dict[str, Any]] = run_live_multiciv,
) -> StrategicDivergenceReport:
    rows: List[StrategicVariantResult] = []
    for index, variant in enumerate(list(variants or default_variants()), start=1):
        run_args = live_args_for_variant(
            mode=mode,
            seed=seed,
            variant=variant,
            index=index,
            max_turns=max_turns,
            max_steps=max_steps,
            civs=civs,
            out_dir=out_dir,
            prefix=prefix,
        )
        with fixed_goal_env(variant.goal):
            try:
                report = runner(run_args)
            except Exception as exc:
                report = {
                    "ok": False,
                    "errors": [repr(exc)],
                    "turn_end": None,
                    "trace_path": run_args.trace_out,
                }
        rows.append(_variant_result(variant, report))
    findings = _findings(
        rows,
        max_turns=max_turns,
        min_expansion_city_count=min_expansion_city_count,
        city_gate_turn=city_gate_turn,
        role_divergence_gate_turn=role_divergence_gate_turn,
    )
    return StrategicDivergenceReport(
        ok=all(row.ok for row in rows) and not findings,
        mode=mode,
        seed=seed,
        max_turns=max_turns,
        max_steps=max_steps,
        min_expansion_city_count=min_expansion_city_count,
        city_gate_turn=city_gate_turn,
        role_divergence_gate_turn=role_divergence_gate_turn,
        variants=rows,
        findings=findings,
    )


def rescore_strategic_divergence_reports(
    report_paths: Iterable[str | Path],
    *,
    mode: str = "government_hybrid",
    seed: int = 410,
    variants: Optional[Iterable[StrategicVariant]] = None,
    max_turns: int = 25,
    max_steps: int = 340,
    min_expansion_city_count: int = 2,
    city_gate_turn: int = 20,
    role_divergence_gate_turn: int = 20,
) -> StrategicDivergenceReport:
    """Re-score completed live reports without re-running Freeciv.

    This is useful when the validation gate changes, for example raising the
    expansion requirement from "survived to two cities" to "hit third city by
    turn 20." The saved live reports are treated as immutable evidence.
    """
    paths = [Path(path) for path in report_paths]
    chosen_variants = list(variants or default_variants())
    if len(paths) != len(chosen_variants):
        raise ValueError(
            "existing report count must match variant count: "
            f"{len(paths)} reports for {len(chosen_variants)} variants"
        )
    rows = [
        _variant_result(variant, _load_report(path))
        for variant, path in zip(chosen_variants, paths)
    ]
    findings = _findings(
        rows,
        max_turns=max_turns,
        min_expansion_city_count=min_expansion_city_count,
        city_gate_turn=city_gate_turn,
        role_divergence_gate_turn=role_divergence_gate_turn,
    )
    return StrategicDivergenceReport(
        ok=all(row.ok for row in rows) and not findings,
        mode=mode,
        seed=seed,
        max_turns=max_turns,
        max_steps=max_steps,
        min_expansion_city_count=min_expansion_city_count,
        city_gate_turn=city_gate_turn,
        role_divergence_gate_turn=role_divergence_gate_turn,
        variants=rows,
        findings=findings,
    )


def _load_report(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def _variant_result(variant: StrategicVariant,
                    report: Mapping[str, Any]) -> StrategicVariantResult:
    last = dict(report.get("last") or {})
    snapshot = dict(report.get("team_snapshot") or {})
    task_board = dict(snapshot.get("tensor_task_board") or {})
    government_plan = dict(snapshot.get("government_plan") or {})
    council = _latest_council(last, snapshot)
    interaction = dict(report.get("interaction_summary") or {})
    return StrategicVariantResult(
        name=variant.name,
        goal=dict(variant.goal),
        expected_agenda=variant.expected_agenda,
        expected_doctrine=variant.expected_doctrine,
        expected_task_agents=list(variant.expected_task_agents),
        ok=bool(report.get("ok")),
        errors=[str(item) for item in report.get("errors") or []],
        turn_end=report.get("turn_end"),
        own_city_count=int(last.get("own_city_count") or 0),
        own_unit_count=int(last.get("own_unit_count") or 0),
        agenda=_agenda_from_council_or_plan(council, government_plan),
        doctrine=_doctrine_from_council_or_plan(council, government_plan),
        task_agents=sorted({
            str(task.get("tensor_agent"))
            for task in task_board.get("tasks") or []
            if isinstance(task, Mapping)
        }),
        council_executor_roles=_council_executor_roles(council),
        source_totals={
            str(key): float(value)
            for key, value in (interaction.get("source_totals") or {}).items()
        },
        role_totals={
            str(key): float(value)
            for key, value in (interaction.get("role_totals") or {}).items()
        },
        report_path=str(report.get("trace_path") or "").replace(".jsonl", ".json"),
        trace_path=str(report.get("trace_path") or ""),
        growth_trace_path=str(report.get("trace_path") or "").replace(".jsonl", "_steps.jsonl"),
        llm_only_log_path=str(report.get("trace_path") or "").replace(".jsonl", "_llm_only.jsonl"),
    )


def _findings(rows: List[StrategicVariantResult],
              *,
              max_turns: int,
              min_expansion_city_count: int,
              city_gate_turn: int,
              role_divergence_gate_turn: int) -> List[str]:
    findings: List[str] = []
    if not rows:
        return ["no_variant_runs"]
    if any(not row.ok for row in rows):
        findings.append("variant_run_failed")
    if len({tuple(row.task_agents) for row in rows}) <= 1:
        handoff_vectors = {tuple(row.council_executor_roles) for row in rows}
        if len(handoff_vectors) <= 1:
            findings.append("task_agents_did_not_diverge")
    if len({row.agenda for row in rows}) <= 1:
        findings.append("government_agenda_did_not_diverge")
    if len({row.doctrine for row in rows}) <= 1:
        findings.append("government_doctrine_did_not_diverge")
    role_vectors = {
        tuple(sorted((key, round(value, 3)) for key, value in row.role_totals.items()))
        for row in rows
    }
    if max_turns >= role_divergence_gate_turn and len(role_vectors) <= 1:
        findings.append("role_distribution_did_not_diverge")
    for row in rows:
        if row.expected_agenda and row.agenda != row.expected_agenda:
            findings.append(f"{row.name}_expected_agenda_mismatch")
        if row.expected_doctrine and row.doctrine != row.expected_doctrine:
            findings.append(f"{row.name}_expected_doctrine_mismatch")
        missing = sorted(set(row.expected_task_agents) - set(row.task_agents))
        if missing:
            findings.append(f"{row.name}_expected_task_agents_missing")
    if max_turns >= city_gate_turn and min_expansion_city_count > 0:
        for row in rows:
            if _is_expansion_row(row) and row.own_city_count < min_expansion_city_count:
                findings.append(f"{row.name}_city_count_below_min")
    return findings


def _is_expansion_row(row: StrategicVariantResult) -> bool:
    return (
        row.name == "expansion"
        or row.expected_doctrine == "expansion"
        or float(row.goal.get("expansion", 0.0) or 0.0) >= 0.5
    )


def _latest_council(last: Mapping[str, Any],
                    snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    council = last.get("latest_council")
    if isinstance(council, Mapping):
        return dict(council)
    rows = snapshot.get("council")
    if isinstance(rows, list) and rows:
        tail = rows[-1]
        if isinstance(tail, Mapping):
            return dict(tail)
    return {}


def _agenda_from_council_or_plan(council: Mapping[str, Any],
                                 government_plan: Mapping[str, Any]) -> str:
    domain = str(council.get("agenda_domain") or "")
    mapped = {
        "expansion": "interior",
        "war": "defense",
        "science": "science",
        "diplomacy": "foreign_affairs",
        "economy": "treasury",
        "domestic": "interior",
    }.get(domain, "")
    if mapped:
        return mapped
    return str(government_plan.get("agenda") or "")


def _doctrine_from_council_or_plan(council: Mapping[str, Any],
                                   government_plan: Mapping[str, Any]) -> str:
    winner = council.get("winner") if isinstance(council, Mapping) else {}
    if isinstance(winner, Mapping) and winner.get("doctrine"):
        return str(winner.get("doctrine"))
    return str(council.get("doctrine") or government_plan.get("doctrine") or "")


def _council_executor_roles(council: Mapping[str, Any]) -> List[str]:
    rows = council.get("executor_handoffs") if isinstance(council, Mapping) else []
    out = {
        str(row.get("recipient"))
        for row in rows or []
        if isinstance(row, Mapping) and row.get("recipient")
    }
    return sorted(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="government_hybrid")
    parser.add_argument("--seed", type=int, default=410)
    parser.add_argument("--max-turns", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=340)
    parser.add_argument("--civs", type=int, default=4)
    parser.add_argument("--out-dir", default="traces/runs/live_multiciv")
    parser.add_argument("--prefix", default="strategic_divergence")
    parser.add_argument("--min-expansion-city-count", type=int, default=2)
    parser.add_argument("--city-gate-turn", type=int, default=20)
    parser.add_argument("--role-divergence-gate-turn", type=int, default=20)
    parser.add_argument(
        "--existing-report",
        action="append",
        default=[],
        help="Re-score a completed live report instead of running Freeciv. "
             "Pass once per variant in default variant order.",
    )
    parser.add_argument("--out", default="traces/diagnostics/strategic_divergence_benchmark.json")
    args = parser.parse_args()
    if args.existing_report:
        report = rescore_strategic_divergence_reports(
            args.existing_report,
            mode=args.mode,
            seed=args.seed,
            max_turns=args.max_turns,
            max_steps=args.max_steps,
            min_expansion_city_count=args.min_expansion_city_count,
            city_gate_turn=args.city_gate_turn,
            role_divergence_gate_turn=args.role_divergence_gate_turn,
        )
    else:
        report = run_strategic_divergence_benchmark(
            mode=args.mode,
            seed=args.seed,
            max_turns=args.max_turns,
            max_steps=args.max_steps,
            civs=args.civs,
            out_dir=args.out_dir,
            prefix=args.prefix,
            min_expansion_city_count=args.min_expansion_city_count,
            city_gate_turn=args.city_gate_turn,
            role_divergence_gate_turn=args.role_divergence_gate_turn,
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
