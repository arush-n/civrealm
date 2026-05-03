"""Filter existing live traces into Stage-2 BC training examples.

Stage-2 is defined by evidence that a run reached the fourth-city or first
wonder frontier. This module does not invent labels; it tags existing action
records from qualifying reports so the BC loader can upweight them.
"""
from __future__ import annotations

import argparse
import glob
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence

from civrealm.civ_team.train.stage2_trace_features import (
    qualifies_stage2,
    stage2_metrics,
    stage_focus,
    stage_progress,
    stage_reason,
    sum_focus_counts,
)


@dataclass(frozen=True)
class Stage2TraceFilterConfig:
    inputs: tuple[str, ...] = ()
    glob_patterns: tuple[str, ...] = ("traces/runs/live_multiciv/*.json",)
    out: str = "traces/training/stage2_dataset.jsonl"
    min_city_count: int = 4
    min_wonder_count: int = 1
    stage: str = "2"
    focused_only: bool = False
    focus_window_turns: int = 8


def filter_stage2_traces(cfg: Stage2TraceFilterConfig) -> Dict[str, Any]:
    """Write tagged action rows from reports that qualify for Stage-2."""
    candidates = _candidate_paths(cfg.inputs, cfg.glob_patterns)
    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    qualifying = []
    decision_count = 0
    skipped_missing_trace = 0
    with out.open("w", encoding="utf-8") as handle:
        for path in candidates:
            report = _load_json(path)
            if not report:
                continue
            metrics = stage2_metrics(report)
            if not qualifies_stage2(metrics, cfg):
                continue
            trace_path = _trace_path(path, report)
            if not trace_path.exists():
                skipped_missing_trace += 1
                continue
            rows_written = 0
            focus_counts: Dict[str, int] = {}
            for record in _iter_jsonl(trace_path):
                if record.get("type", "action") != "action" or not record.get("action"):
                    continue
                focus = stage_focus(record, metrics, cfg)
                if cfg.focused_only and focus == "generic":
                    continue
                tagged = dict(record)
                tagged["stage"] = cfg.stage
                tagged["training_stage"] = f"stage{cfg.stage}"
                tagged["stage_reason"] = stage_reason(metrics, cfg)
                tagged["stage_focus"] = focus
                tagged["stage_progress"] = stage_progress(record, metrics)
                tagged["stage_source_report"] = str(path)
                tagged["stage_source_trace"] = str(trace_path)
                tagged["stage_metrics"] = dict(metrics)
                handle.write(json.dumps(tagged, sort_keys=True, default=str) + "\n")
                rows_written += 1
                focus_counts[focus] = focus_counts.get(focus, 0) + 1
            decision_count += rows_written
            qualifying.append({"report": str(path), "trace": str(trace_path), "decisions": rows_written, "focus_counts": focus_counts, **metrics})
    thresholds = {"min_city_count": int(cfg.min_city_count), "min_wonder_count": int(cfg.min_wonder_count), "stage": cfg.stage, "focused_only": bool(cfg.focused_only), "focus_window_turns": int(cfg.focus_window_turns)}
    return {"kind": "civteam.stage2_trace_filter.v1", "out": str(out), "candidate_reports": len(candidates), "qualifying_reports": len(qualifying), "decisions": decision_count, "skipped_missing_trace": skipped_missing_trace, "thresholds": thresholds, "focus_counts": sum_focus_counts(qualifying), "qualifying": qualifying}


def _candidate_paths(inputs: Sequence[str], patterns: Sequence[str]) -> List[Path]:
    seen = set()
    out: List[Path] = []
    for raw in [*inputs, *patterns]:
        matches = glob.glob(raw, recursive=True) if any(ch in raw for ch in "*?[") else [raw]
        for match in matches:
            path = Path(match)
            if path.suffix.lower() != ".json" or not path.exists():
                continue
            key = str(path.resolve())
            if key in seen:
                continue
            seen.add(key)
            out.append(path)
    return sorted(out)


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                yield payload


def _trace_path(report_path: Path, report: Mapping[str, Any]) -> Path:
    trace = report.get("trace_path")
    return Path(str(trace)) if trace else report_path.with_suffix(".jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--glob", action="append", dest="globs", default=[])
    parser.add_argument("--out", default=Stage2TraceFilterConfig.out)
    parser.add_argument("--min-city-count", type=int, default=4)
    parser.add_argument("--min-wonder-count", type=int, default=1)
    parser.add_argument("--stage", default="2")
    parser.add_argument("--focused-only", action="store_true")
    parser.add_argument("--focus-window-turns", type=int, default=8)
    args = parser.parse_args()
    cfg = Stage2TraceFilterConfig(inputs=tuple(args.input or ()), glob_patterns=tuple(args.globs or Stage2TraceFilterConfig.glob_patterns), out=args.out, min_city_count=args.min_city_count, min_wonder_count=args.min_wonder_count, stage=args.stage, focused_only=bool(args.focused_only), focus_window_turns=int(args.focus_window_turns))
    report = filter_stage2_traces(cfg)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
