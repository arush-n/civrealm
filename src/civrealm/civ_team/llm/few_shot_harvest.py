"""Harvest strategist few-shot examples from successful live trace reports."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence

from civrealm.civ_team.llm.few_shot_bank import DEFAULT_BANK_PATH


@dataclass(frozen=True)
class FewShotHarvestConfig:
    reports: tuple[str, ...] = ("traces/training/bc_third_city_promotion_report.json",)
    traces: tuple[str, ...] = ()
    out: str = str(DEFAULT_BANK_PATH)
    max_examples: int = 30
    min_cities: int = 3


def harvest_few_shots(cfg: FewShotHarvestConfig) -> Dict[str, Any]:
    """Write compact `(phase, contact, city bucket) -> goal` examples."""
    trace_specs = list(_trace_specs_from_reports(cfg.reports, cfg.min_cities))
    trace_specs.extend({"path": Path(path), "outcome": "manual_trace", "report": ""} for path in cfg.traces)
    examples: List[Dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    for spec in trace_specs:
        for row in _iter_jsonl(spec["path"]):
            ex = _example_from_action(row, spec)
            if ex is None:
                continue
            key = (ex["phase"], ex["contact"], ex["cities_bucket"], json.dumps(ex["goal"], sort_keys=True))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            examples.append(ex)
            if len(examples) >= int(cfg.max_examples):
                break
        if len(examples) >= int(cfg.max_examples):
            break

    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for ex in examples:
            handle.write(json.dumps(ex, sort_keys=True, default=str) + "\n")
    return {"kind": "civteam.few_shot_harvest.v1", "out": str(out), "examples": len(examples), "source_traces": len(trace_specs)}


def _trace_specs_from_reports(reports: Sequence[str],
                              min_cities: int) -> Iterator[Dict[str, Any]]:
    for raw in reports:
        path = Path(raw)
        report = _load_json(path)
        if not report:
            continue
        for candidate in _candidate_report_rows(report):
            stats = candidate.get("candidate") or candidate.get("summary") or candidate
            if int(stats.get("own_city_count") or 0) < int(min_cities):
                continue
            trace_path = _action_trace_path(Path(str(candidate.get("candidate_path") or "")))
            if trace_path is None:
                continue
            yield {"path": trace_path, "outcome": _outcome_from_stats(stats), "report": str(path)}


def _candidate_report_rows(report: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    growth = report.get("growth") if isinstance(report.get("growth"), Mapping) else {}
    rows = growth.get("pairs") if isinstance(growth.get("pairs"), list) else []
    return [row for row in rows if isinstance(row, Mapping)]


def _action_trace_path(report_path: Path) -> Path | None:
    if not str(report_path):
        return None
    candidates = []
    if report_path.suffix == ".jsonl":
        candidates.append(report_path)
    elif report_path.suffix == ".json":
        candidates.extend([
            report_path.with_name(report_path.stem + "_actions.jsonl"),
            report_path.with_suffix(".jsonl"),
        ])
    for path in candidates:
        if path.exists():
            return path
    return None


def _example_from_action(row: Mapping[str, Any],
                         spec: Mapping[str, Any]) -> Dict[str, Any] | None:
    goal = row.get("goal")
    if not isinstance(goal, Mapping):
        return None
    opening = row.get("opening_plan") if isinstance(row.get("opening_plan"), Mapping) else {}
    opening_state = opening.get("state") if isinstance(opening.get("state"), Mapping) else {}
    frame = row.get("environment_frame") if isinstance(row.get("environment_frame"), Mapping) else {}
    facts = frame.get("facts") if isinstance(frame.get("facts"), Mapping) else {}
    phase = str(opening_state.get("phase") or frame.get("phase") or "bootstrap")
    cities = _int(opening_state.get("cities", facts.get("cities", row.get("own_city_count"))))
    enemy_units = _int(opening_state.get("enemy_units", facts.get("enemy_units", 0)))
    fronts = row.get("fronts") if isinstance(row.get("fronts"), Mapping) else {}
    max_threat = _float(fronts.get("max_threat", facts.get("max_threat", 0.0)))
    return {
        "phase": phase,
        "contact": bool(enemy_units > 0 or max_threat >= 0.35),
        "cities_bucket": max(0, min(4, cities)),
        "goal": _compact_goal(goal),
        "outcome": str(spec.get("outcome") or "successful_trace"),
        "source_trace": str(spec.get("path") or ""),
        "source_report": str(spec.get("report") or ""),
        "turn": _int(row.get("turn")),
    }


def _compact_goal(goal: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "expansion": _float(goal.get("expansion")),
        "military": _float(goal.get("military")),
        "tech": _float(goal.get("tech")),
        "diplomacy": _float(goal.get("diplomacy")),
        "primary_rival": goal.get("primary_rival"),
        "stance": dict(goal.get("stance") or {}),
        "tech_focus": list(goal.get("tech_focus") or [])[:4],
        "build_focus": list(goal.get("build_focus") or [])[:4],
        "notes": str(goal.get("notes") or "")[:180],
    }


def _outcome_from_stats(stats: Mapping[str, Any]) -> str:
    cities = _int(stats.get("own_city_count", stats.get("max_own_city_count")))
    wonder_turn = _int(stats.get("first_wonder_turn"))
    if wonder_turn > 0:
        return f"first_wonder_by_turn_{wonder_turn}"
    if cities >= 4:
        return "reached_4_cities"
    if cities >= 3:
        return "reached_3_cities"
    return "successful_trace"


def _iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("type", "action") == "action":
                yield row


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="append", default=[])
    parser.add_argument("--trace", action="append", default=[])
    parser.add_argument("--out", default=str(DEFAULT_BANK_PATH))
    parser.add_argument("--max-examples", type=int, default=30)
    parser.add_argument("--min-cities", type=int, default=3)
    args = parser.parse_args()
    cfg = FewShotHarvestConfig(
        reports=tuple(args.report or FewShotHarvestConfig.reports),
        traces=tuple(args.trace or ()),
        out=args.out,
        max_examples=args.max_examples,
        min_cities=args.min_cities,
    )
    print(json.dumps(harvest_few_shots(cfg), indent=2))


if __name__ == "__main__":
    main()
