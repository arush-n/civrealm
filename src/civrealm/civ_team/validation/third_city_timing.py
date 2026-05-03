"""Analyze live growth reports for third-city timing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Optional


def analyze_third_city(paths: Iterable[str | Path],
                       *,
                       threshold: int = 3) -> Dict[str, Any]:
    """Return per-run and aggregate third-city timing metrics."""
    rows = [_analyze_one(Path(path), threshold=threshold) for path in paths]
    return {
        "type": "third_city_timing_report",
        "threshold": threshold,
        "ok": bool(rows) and any(row["reached_threshold"] for row in rows),
        "aggregate": _aggregate(rows),
        "rows": rows,
    }


def _analyze_one(path: Path, *, threshold: int) -> Dict[str, Any]:
    payload = _load(path)
    records = _records(payload)
    reached = _first_reach(records, threshold)
    final = records[-1] if records else {}
    return {
        "path": path.as_posix(),
        "mode": payload.get("mode") if isinstance(payload, Mapping) else None,
        "seed": payload.get("seed") if isinstance(payload, Mapping) else None,
        "ok": bool(payload.get("ok", bool(records))) if isinstance(payload, Mapping) else bool(records),
        "turn_end": payload.get("turn_end") if isinstance(payload, Mapping) else final.get("turn"),
        "steps": payload.get("steps") if isinstance(payload, Mapping) else len(records),
        "final_city_count": int(final.get("own_city_count", 0) or 0),
        "final_unit_count": int(final.get("own_unit_count", 0) or 0),
        "reached_threshold": reached is not None,
        "third_city_turn": reached.get("turn") if reached else None,
        "third_city_step": reached.get("step") if reached else None,
    }


def _load(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _records(payload: Any) -> List[Mapping[str, Any]]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, Mapping)]
    if not isinstance(payload, Mapping):
        return []
    rows = payload.get("per_turn")
    if isinstance(rows, list) and rows:
        return [row for row in rows if isinstance(row, Mapping)]
    return [
        row for row in (payload.get("first"), payload.get("last"))
        if isinstance(row, Mapping)
    ]


def _first_reach(records: List[Mapping[str, Any]],
                 threshold: int) -> Optional[Mapping[str, Any]]:
    for row in records:
        if int(row.get("own_city_count", 0) or 0) >= threshold:
            return row
    return None


def _aggregate(rows: List[Mapping[str, Any]]) -> Dict[str, Any]:
    by_mode: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        by_mode.setdefault(str(row.get("mode") or "unknown"), []).append(row)
    return {
        mode: {
            "runs": len(items),
            "ok_runs": sum(1 for row in items if row.get("ok")),
            "reached_runs": sum(1 for row in items if row.get("reached_threshold")),
            "reach_rate": (
                sum(1 for row in items if row.get("reached_threshold")) / len(items)
                if items else 0.0
            ),
            "mean_final_city_count": mean(
                int(row.get("final_city_count", 0) or 0) for row in items
            ),
            "mean_final_unit_count": mean(
                int(row.get("final_unit_count", 0) or 0) for row in items
            ),
            "mean_third_city_turn": _mean_reached_turn(items),
        }
        for mode, items in sorted(by_mode.items())
    }


def _mean_reached_turn(rows: List[Mapping[str, Any]]) -> Optional[float]:
    turns = [
        int(row["third_city_turn"])
        for row in rows
        if row.get("third_city_turn") is not None
    ]
    return mean(turns) if turns else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="append", required=True)
    parser.add_argument("--threshold", type=int, default=3)
    parser.add_argument("--out", default="traces/diagnostics/third_city_timing.json")
    args = parser.parse_args()
    report = analyze_third_city(args.report, threshold=args.threshold)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
