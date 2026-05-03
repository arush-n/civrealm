"""Run and summarize LLM optimization profiling gates."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional


@dataclass(frozen=True)
class ProfileRun:
    name: str
    group: str
    max_turns: int
    env: Dict[str, str] = field(default_factory=dict)
    flags: tuple[str, ...] = ()


def profile_plan(out_dir: str = "traces/profiling",
                 seed: int = 410,
                 mode: str = "government_hybrid") -> List[Dict[str, Any]]:
    base_env = {
        "CIVTEAM_OLLAMA_MODEL": "qwen3.5:0.8b",
        "CIVTEAM_OLLAMA_SWARM_MODEL": "qwen3.5:0.8b",
        "CIVTEAM_OLLAMA_KEEPALIVE_HTTP": "1",
    }
    runs = [
        ProfileRun("cache_baseline_50t", "cache", 50,
                   {"CIVTEAM_STRATEGIST_TURN_CACHE": "1"},
                   ("--llm-every-step", "--sync-strategist", "--strategist-turn-cache")),
        ProfileRun("parallel_off_25t", "parallel", 25,
                   {"CIVTEAM_PARALLEL_SUBAGENTS": "0"}, ("--llm-every-step",)),
        ProfileRun("parallel_on_25t", "parallel", 25,
                   {"CIVTEAM_PARALLEL_SUBAGENTS": "1"}, ("--llm-every-step",)),
        ProfileRun("structured_off_25t", "structured", 25,
                   {"CIVTEAM_OLLAMA_STRUCTURED_OUTPUT": "0"}, ("--llm-every-step", "--sync-strategist")),
        ProfileRun("structured_on_25t", "structured", 25,
                   {"CIVTEAM_OLLAMA_STRUCTURED_OUTPUT": "1"}, ("--llm-every-step", "--sync-strategist")),
        ProfileRun("fewshot_on_25t", "fewshot", 25, {}, ("--llm-every-step", "--sync-strategist")),
        ProfileRun("fewshot_off_25t", "fewshot", 25,
                   {"CIVTEAM_FEW_SHOT_BANK": "off"}, ("--llm-every-step", "--sync-strategist")),
    ]
    plan = []
    for run in runs:
        stem = Path(out_dir) / run.name
        args = [
            sys.executable, "-m", "civrealm.civ_team.validation.live_multiciv",
            "--mode", mode, "--civs", "4", "--max-turns", str(run.max_turns),
            "--max-steps", str(run.max_turns * 80), "--seed", str(seed),
            "--source-policy", "prefer_model", "--print-every", "25",
            "--server-timeout", "60", "--begin-turn-timeout", "60",
            "--wait-for-timeout", "60", "--compact-growth-trace",
            "--trace-out", str(stem) + ".jsonl",
            "--growth-trace-out", str(stem) + "_steps.jsonl",
            "--heartbeat-out", str(stem) + "_heartbeat.jsonl",
            "--out", str(stem) + ".json",
            *run.flags,
        ]
        plan.append({"name": run.name, "group": run.group,
                     "env": {**base_env, **run.env}, "args": args,
                     "report": str(stem) + ".json"})
    return plan


def execute_plan(plan: Iterable[Mapping[str, Any]], *, skip_existing: bool = True) -> None:
    for item in plan:
        report = Path(str(item["report"]))
        if skip_existing and report.exists():
            continue
        env = os.environ.copy()
        env.update({str(k): str(v) for k, v in dict(item.get("env") or {}).items()})
        subprocess.run(list(item["args"]), env=env, check=True)


def summarize_reports(plan: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for item in plan:
        report_path = Path(str(item["report"]))
        report = _load_json(report_path)
        heartbeat_path = Path(str(report.get("heartbeat_path") or report_path.with_name(report_path.stem + "_heartbeat.jsonl")))
        metrics = (((report.get("team_snapshot") or {}).get("metrics")) or
                   ((report.get("snapshot") or {}).get("metrics")) or {})
        rows.append({"name": item["name"], "group": item["group"],
                     "report": str(report_path), **_metric_summary(metrics),
                     **_heartbeat_summary(heartbeat_path),
                     "own_city_count": _last_city_count(report),
                     "ok": bool(report.get("ok")) if report else False})
    return rows


def write_markdown(rows: List[Mapping[str, Any]],
                   out: str = "traces/profiling/llm_opts_2026_05.md") -> str:
    by_name = {row["name"]: row for row in rows}
    decisions = [
        _cache_decision(by_name.get("cache_baseline_50t", {})),
        _parallel_decision(by_name.get("parallel_off_25t", {}), by_name.get("parallel_on_25t", {})),
        _structured_decision(by_name.get("structured_off_25t", {}), by_name.get("structured_on_25t", {})),
        _fewshot_decision(by_name.get("fewshot_off_25t", {}), by_name.get("fewshot_on_25t", {})),
    ]
    lines = [
        "# LLM Optimization Profiling 2026-05",
        "",
        "| Gate | Result | Decision |",
        "|---|---|---|",
    ]
    lines.extend(f"| {d['gate']} | {d['result']} | {d['decision']} |" for d in decisions)
    lines.extend(["", "## Raw Runs", "", "| Run | OK | Calls | Hit Rate | Retries | Repairs | Mean Act Sec | Cities |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['ok']} | {row['strategist_calls']:.0f} | "
            f"{row['cache_hit_rate']:.2%} | {row['strategist_retries']:.0f} | "
            f"{row['strategist_repairs']:.0f} | {row['mean_act_sec']:.3f} | {row['own_city_count']} |"
        )
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(target)


def _metric_summary(metrics: Mapping[str, Any]) -> Dict[str, float]:
    hits = _m(metrics, "llm.cache.hit.strategist") + _m(metrics, "llm.cache_hit.strategist")
    misses = _m(metrics, "llm.cache.miss.strategist")
    calls = _m(metrics, "llm.call.strategist")
    retries = _m(metrics, "llm.retry.strategist") + _m(metrics, "llm.retry.strategist.contract")
    repairs = _m(metrics, "llm.repair.local.strategist")
    denom = hits + misses if hits + misses > 0 else hits + calls
    return {
        "strategist_calls": calls, "cache_hits": hits, "cache_misses": misses,
        "cache_hit_rate": hits / denom if denom else 0.0,
        "cache_skip_repair": _m(metrics, "llm.cache.skip.repair.strategist"),
        "strategist_retries": retries, "strategist_repairs": repairs,
        "parallel_batches": _m(metrics, "swarm.subagent.parallel.batch"),
        "serial_batches": _m(metrics, "swarm.subagent.serial.batch"),
        "multi_batches": _m(metrics, "swarm.subagent.batch.multi"),
    }


def _heartbeat_summary(path: Path) -> Dict[str, float]:
    starts: Dict[int, float] = {}
    durations: List[float] = []
    for row in _iter_jsonl(path):
        step = int(row.get("step", 0) or 0)
        if row.get("event") == "act_start":
            starts[step] = float(row.get("elapsed_sec", 0.0) or 0.0)
        elif row.get("event") == "act_done" and step in starts:
            durations.append(max(0.0, float(row.get("elapsed_sec", 0.0) or 0.0) - starts[step]))
    return {"mean_act_sec": sum(durations) / len(durations) if durations else 0.0,
            "act_samples": float(len(durations))}


def _cache_decision(row: Mapping[str, Any]) -> Dict[str, str]:
    hit = float(row.get("cache_hit_rate", 0.0))
    skip = float(row.get("cache_skip_repair", 0.0))
    miss = max(1.0, float(row.get("cache_misses", 0.0)))
    ok = hit >= 0.30 and skip / miss < 0.50
    return {"gate": "A1 strategist cache", "result": f"hit={hit:.1%}, repair-skip/miss={skip/miss:.1%}",
            "decision": "keep/widen later" if ok else "signature too fine; widen buckets"}


def _parallel_decision(off: Mapping[str, Any], on: Mapping[str, Any]) -> Dict[str, str]:
    speedup = _safe_div(float(off.get("mean_act_sec", 0.0)), float(on.get("mean_act_sec", 0.0)))
    return {"gate": "A2 parallel subagents", "result": f"speedup={speedup:.2f}x",
            "decision": "flip default on" if speedup >= 1.5 else "leave gated"}


def _structured_decision(off: Mapping[str, Any], on: Mapping[str, Any]) -> Dict[str, str]:
    drop = 1.0 - _safe_div(float(on.get("strategist_retries", 0.0)), float(off.get("strategist_retries", 0.0)))
    penalty = _safe_div(float(on.get("mean_act_sec", 0.0)), float(off.get("mean_act_sec", 0.0))) - 1.0
    ok = drop >= 0.80 and penalty < 0.15
    return {"gate": "A3 structured output", "result": f"retry_drop={drop:.1%}, latency_penalty={penalty:.1%}",
            "decision": "enable" if ok else "leave off by default"}


def _fewshot_decision(off: Mapping[str, Any], on: Mapping[str, Any]) -> Dict[str, str]:
    off_bad = float(off.get("strategist_retries", 0.0)) + float(off.get("strategist_repairs", 0.0))
    on_bad = float(on.get("strategist_retries", 0.0)) + float(on.get("strategist_repairs", 0.0))
    city_delta = int(on.get("own_city_count", 0)) - int(off.get("own_city_count", 0))
    return {"gate": "A4 few-shot bank", "result": f"contract_delta={on_bad - off_bad:+.0f}, city_delta={city_delta:+d}",
            "decision": "keep bank" if on_bad <= off_bad or city_delta > 0 else "disable until better exemplars"}


def _m(metrics: Mapping[str, Any], key: str) -> float:
    try:
        return float(metrics.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 1e-9 else 0.0


def _last_city_count(report: Mapping[str, Any]) -> int:
    try:
        return int(((report.get("last") or {}).get("own_city_count")) or 0)
    except (TypeError, ValueError):
        return 0


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return []
    return (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="traces/profiling")
    ap.add_argument("--markdown-out", default="traces/profiling/llm_opts_2026_05.md")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--no-skip-existing", action="store_true")
    args = ap.parse_args()
    plan = profile_plan(args.out_dir)
    if args.execute:
        execute_plan(plan, skip_existing=not args.no_skip_existing)
    rows = summarize_reports(plan)
    print(json.dumps({"runs": rows, "markdown": write_markdown(rows, args.markdown_out)}, indent=2))


if __name__ == "__main__":
    main()
