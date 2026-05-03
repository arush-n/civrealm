"""Live same-seed gate for Stage-2 behavior-cloned executor checkpoints.

Stage 2 is the first point where "more cities" is not enough. The candidate
must preserve the promoted third-city behavior while adding the next milestone:
reach the fourth-city floor before shifting governor production toward a first
wonder/economy build.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from civrealm.civ_team.validation.live_multiciv import _action_summary, run_live_multiciv


DEFAULT_BASELINE_CKPT = "ckpts/civ_team/executor_bc_agent_state.pt"
DEFAULT_CANDIDATE_CKPT = "ckpts/civ_team/executor_bc_stage2_fourth_city_wonder_candidate.pt"


def run_stage2_bc_benchmark(
    *,
    seeds: Iterable[int],
    baseline_ckpt: str = DEFAULT_BASELINE_CKPT,
    candidate_ckpt: str = DEFAULT_CANDIDATE_CKPT,
    civs: int = 4,
    max_turns: int = 40,
    max_steps: int = 1200,
    out_dir: str = "traces/runs/live_multiciv",
    prefix: str = "stage2_bc_gate",
    model: str = "qwen3.5:0.8b",
    runner: Optional[Callable[[argparse.Namespace], Dict[str, Any]]] = None,
    run_timeout_sec: Optional[float] = None,
    continue_after_timeout: bool = True,
    client_port_base: Optional[int] = None,
    reset_retries: int = 1,
    min_fourth_city_seeds: int = 1,
    min_wonder_seeds: int = 0,
    max_third_city_regression_turns: int = 2,
    variant: str = "both",
) -> Dict[str, Any]:
    """Run baseline/candidate BC checkpoints on matched live seeds."""
    runner = runner or run_live_multiciv
    os.environ.setdefault("CIVTEAM_OLLAMA_MODEL", model)
    os.environ.setdefault("CIVTEAM_OLLAMA_SWARM_MODEL", model)
    seed_list = [int(seed) for seed in seeds]
    reports: List[Dict[str, Any]] = []
    errors: List[str] = []
    variants = _variants_for_run(variant, baseline_ckpt, candidate_ckpt)
    abort_remaining = False
    run_index = 0
    for seed in seed_list:
        for label, ckpt in variants:
            attempt = 0
            while True:
                attempt += 1
                run_index += 1
                args = _args(label, seed, run_index, civs, max_turns,
                             max_steps, out_dir, prefix, client_port_base)
                try:
                    _reserve_client_port_if_needed(args, runner)
                    report = _run_one(
                        args,
                        ckpt,
                        runner=runner,
                        run_timeout_sec=run_timeout_sec,
                    )
                    report["stage2_variant"] = label
                    report["checkpoint"] = ckpt
                    if attempt > 1:
                        report["reset_retry_attempts"] = attempt - 1
                    reports.append(report)
                    break
                except Exception as exc:
                    if (
                        attempt <= max(0, int(reset_retries))
                        and _failed_before_observation(args, exc)
                    ):
                        errors.append(
                            f"{label} seed={seed} attempt={attempt}: "
                            f"pre-observation reset failure; retrying on next port: {exc!r}"
                        )
                        continue
                    errors.append(f"{label} seed={seed}: {exc!r}")
                    reports.append(_report_from_failed_run(args, label, ckpt, exc))
                    skip_candidate = (
                        label == "baseline"
                        and _should_skip_candidate_after_baseline_failure(args, exc)
                        and not continue_after_timeout
                    )
                    if skip_candidate:
                        run_index += 1
                        cand_args = _args(
                            "candidate", seed, run_index, civs, max_turns,
                            max_steps, out_dir, prefix, client_port_base,
                        )
                        reason = (
                            "skipped because baseline run failed before writing a "
                            "complete report"
                        )
                        errors.append(f"candidate seed={seed}: {reason}")
                        reports.append(_skipped_report(
                            cand_args, "candidate", candidate_ckpt, reason))
                    if (
                        isinstance(exc, TimeoutError)
                        and not _is_port_reservation_timeout(exc)
                        and not continue_after_timeout
                    ):
                        abort_remaining = True
                    break
            if (reports and reports[-1].get("stage2_variant") != label) or abort_remaining:
                break
        if abort_remaining:
            break
    comparison = _comparison(reports)
    gate = _gate(
        comparison,
        errors,
        variant=variant,
        min_fourth_city_seeds=min_fourth_city_seeds,
        min_wonder_seeds=min_wonder_seeds,
        max_third_city_regression_turns=max_third_city_regression_turns,
    )
    return {
        "type": "stage2_bc_live_benchmark",
        "ok": gate["ok"],
        "errors": errors,
        "config": {
            "seeds": seed_list,
            "baseline_ckpt": baseline_ckpt,
            "candidate_ckpt": candidate_ckpt,
            "civs": civs,
            "max_turns": max_turns,
            "max_steps": max_steps,
            "model": model,
            "prefix": prefix,
            "run_timeout_sec": run_timeout_sec,
            "continue_after_timeout": bool(continue_after_timeout),
            "client_port_base": client_port_base,
            "reset_retries": int(reset_retries),
            "min_fourth_city_seeds": int(min_fourth_city_seeds),
            "min_wonder_seeds": int(min_wonder_seeds),
            "max_third_city_regression_turns": int(max_third_city_regression_turns),
            "variant": variant,
        },
        "gate": gate,
        "comparison": comparison,
        "rows": [_row(report) for report in reports],
    }


def _variants_for_run(variant: str,
                      baseline_ckpt: str,
                      candidate_ckpt: str) -> List[tuple[str, str]]:
    name = str(variant or "both").lower()
    if name == "baseline":
        return [("baseline", baseline_ckpt)]
    if name == "candidate":
        return [("candidate", candidate_ckpt)]
    if name != "both":
        raise ValueError(f"unknown stage2 benchmark variant: {variant!r}")
    return [("baseline", baseline_ckpt), ("candidate", candidate_ckpt)]


def _args(label: str, seed: int, index: int, civs: int, max_turns: int,
          max_steps: int, out_dir: str, prefix: str,
          client_port_base: Optional[int] = None) -> argparse.Namespace:
    out = Path(out_dir)
    stem = f"{prefix}_{label}_seed{seed}_{max_turns}t"
    client_port = (
        int(client_port_base) + int(index) - 1
        if client_port_base is not None
        else None
    )
    return argparse.Namespace(
        mode="government_hybrid",
        civs=civs,
        maxplayers=10,
        max_turns=max_turns,
        max_steps=max_steps,
        client_port=client_port,
        username=f"stage2bc{index}",
        seed=seed,
        print_every=25,
        server_timeout=45,
        begin_turn_timeout=60,
        wait_for_timeout=60,
        close_timeout=30,
        model_action_only=False,
        fail_on_silent_fallback=True,
        source_policy="prefer_model",
        llm_every_step=False,
        sync_strategist=False,
        strategist_replan_every=None,
        strategist_turn_cache=False,
        llm_turn_cache=True,
        allow_action_source=None,
        trace_out=str(out / f"{stem}.jsonl"),
        growth_trace_out=str(out / f"{stem}_steps.jsonl"),
        compact_growth_trace=True,
        heartbeat_out=str(out / f"{stem}_heartbeat.jsonl"),
        thought_log_out=None,
        llm_only_log_out=str(out / f"{stem}_llm_only.jsonl"),
        print_thoughts=False,
        out=str(out / f"{stem}.json"),
    )


def _run_one(args: argparse.Namespace,
             ckpt: str,
             *,
             runner: Callable[[argparse.Namespace], Dict[str, Any]],
             run_timeout_sec: Optional[float]) -> Dict[str, Any]:
    if run_timeout_sec and runner is run_live_multiciv:
        return _run_live_with_timeout(args, ckpt, float(run_timeout_sec))
    with _checkpoint_env(ckpt):
        return runner(args)


def _reserve_client_port_if_needed(args: argparse.Namespace,
                                   runner: Callable[[argparse.Namespace], Dict[str, Any]]) -> None:
    """Reserve explicit live ports through CivRealm's allocator when possible."""
    if runner is not run_live_multiciv or args.client_port is None:
        return
    from civrealm.freeciv.utils.port_utils import Ports

    args.client_port = Ports.get(int(args.client_port), timeout_sec=5.0)


def _run_live_with_timeout(args: argparse.Namespace,
                           ckpt: str,
                           timeout_sec: float) -> Dict[str, Any]:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(
        target=_run_live_child,
        args=(args, ckpt, queue),
        daemon=False,
    )
    process.start()
    process.join(timeout=max(0.1, timeout_sec))
    if process.is_alive():
        process.terminate()
        process.join(timeout=10)
        if process.is_alive():  # pragma: no cover - defensive on stuck native processes
            process.kill()
            process.join(timeout=5)
        if Path(args.out).exists():
            report = _load_report(args.out)
            report["post_report_process_timeout"] = True
            report.setdefault("warnings", []).append(
                "live child process exceeded parent timeout after writing report"
            )
            return report
        raise TimeoutError(
            f"live run exceeded {timeout_sec:.1f}s; partial_growth={args.growth_trace_out}"
        )
    message = _queue_get_nowait(queue)
    if message:
        status, payload = message
        if status == "ok":
            return _load_report(args.out)
        raise RuntimeError(str(payload))
    if process.exitcode == 0 and Path(args.out).exists():
        return _load_report(args.out)
    raise RuntimeError(f"live run exited without report; exitcode={process.exitcode}")


def _run_live_child(args: argparse.Namespace, ckpt: str, queue: Any) -> None:
    try:
        with _checkpoint_env(ckpt):
            run_live_multiciv(args)
        queue.put(("ok", {"out": args.out}))
    except BaseException as exc:  # pragma: no cover - subprocess diagnostic path
        queue.put(("error", {
            "type": exc.__class__.__name__,
            "message": str(exc),
            "repr": repr(exc),
        }))


def _queue_get_nowait(queue: Any) -> Any:
    try:
        return queue.get_nowait()
    except Exception:
        return None


def _load_report(path: str) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _report_from_failed_run(args: argparse.Namespace,
                            label: str,
                            ckpt: str,
                            exc: Exception) -> Dict[str, Any]:
    if Path(args.out).exists():
        report = _load_report(args.out)
        report["stage2_variant"] = label
        report["checkpoint"] = ckpt
        if isinstance(exc, TimeoutError):
            report["post_report_process_timeout"] = True
            report.setdefault("warnings", []).append(repr(exc))
        else:
            report.setdefault("errors", []).append(repr(exc))
        return report
    return _error_report(args, label, ckpt, exc)


def _should_skip_candidate_after_baseline_failure(args: argparse.Namespace,
                                                  exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    return not Path(args.out).exists()


def _failed_before_observation(args: argparse.Namespace, exc: Exception) -> bool:
    """Return whether a live run failed before any useful gameplay evidence."""
    if _is_port_reservation_timeout(exc):
        return True
    if isinstance(exc, TimeoutError):
        return False
    growth_rows = _load_partial_growth(args.growth_trace_out)
    if growth_rows:
        return False
    if not Path(args.out).exists():
        return "ServerTimeoutException" in repr(exc)
    try:
        report = _load_report(args.out)
    except Exception:
        return "ServerTimeoutException" in repr(exc)
    if int(report.get("steps", 0) or 0) > 0:
        return False
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    return int(last.get("player_count", 0) or 0) == 0


def _is_port_reservation_timeout(exc: Exception) -> bool:
    return "No idle Freeciv multiplayer port" in repr(exc)


@contextmanager
def _checkpoint_env(path: str):
    previous = os.environ.get("CIVTEAM_BC_EXECUTOR_CKPT")
    os.environ["CIVTEAM_BC_EXECUTOR_CKPT"] = path
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("CIVTEAM_BC_EXECUTOR_CKPT", None)
        else:
            os.environ["CIVTEAM_BC_EXECUTOR_CKPT"] = previous


def _comparison(reports: List[Mapping[str, Any]]) -> Dict[str, Any]:
    by_seed: Dict[int, Dict[str, Mapping[str, Any]]] = {}
    for report in reports:
        by_seed.setdefault(int(report.get("seed", 0) or 0), {})[
            str(report.get("stage2_variant") or "")
        ] = report
    pairs = []
    for seed, rows in sorted(by_seed.items()):
        base = _row(rows.get("baseline", {}))
        cand = _row(rows.get("candidate", {}))
        pairs.append({
            "seed": seed,
            "baseline": base,
            "candidate": cand,
            "city_delta": cand["own_city_count"] - base["own_city_count"],
            "unit_delta": cand["own_unit_count"] - base["own_unit_count"],
            "wonder_delta": cand["wonder_count"] - base["wonder_count"],
        })
    return {
        "pairs": pairs,
        "mean_city_delta": _mean(row["city_delta"] for row in pairs),
        "mean_unit_delta": _mean(row["unit_delta"] for row in pairs),
        "mean_wonder_delta": _mean(row["wonder_delta"] for row in pairs),
        "candidate_ok_runs": sum(1 for row in pairs if row["candidate"]["ok"]),
        "baseline_ok_runs": sum(1 for row in pairs if row["baseline"]["ok"]),
        "candidate_fourth_city_seeds": sum(
            1 for row in pairs if int(row["candidate"].get("fourth_city_turn", 0) or 0) > 0
        ),
        "candidate_wonder_seeds": sum(
            1 for row in pairs if int(row["candidate"].get("wonder_count", 0) or 0) > 0
        ),
    }


def _gate(comparison: Mapping[str, Any],
          errors: List[str],
          *,
          variant: str = "both",
          min_fourth_city_seeds: int = 1,
          min_wonder_seeds: int = 0,
          max_third_city_regression_turns: int = 2) -> Dict[str, Any]:
    findings: List[str] = []
    require_baseline = variant in {"both", "baseline"}
    require_candidate = variant in {"both", "candidate"}
    compare_variants = variant == "both"
    pairs = list(comparison.get("pairs") or [])
    if errors:
        findings.append("run_errors")
    if not pairs:
        findings.append("no_seed_pairs")
    for pair in pairs:
        seed = pair.get("seed")
        base = pair.get("baseline") or {}
        cand = pair.get("candidate") or {}
        if require_candidate and not cand.get("ok"):
            findings.append(f"seed{seed}.candidate_failed")
        if require_baseline and not base.get("ok"):
            findings.append(f"seed{seed}.baseline_failed")
        if require_baseline and float(base.get("checkpoint_loaded", 0.0) or 0.0) < 1.0:
            findings.append(f"seed{seed}.baseline_checkpoint_not_loaded")
        if require_candidate and float(cand.get("checkpoint_loaded", 0.0) or 0.0) < 1.0:
            findings.append(f"seed{seed}.candidate_checkpoint_not_loaded")
        if require_baseline and float(base.get("tensor_policy_actions", 0.0) or 0.0) <= 0.0:
            findings.append(f"seed{seed}.baseline_no_tensor_actions")
        if require_candidate and float(cand.get("tensor_policy_actions", 0.0) or 0.0) <= 0.0:
            findings.append(f"seed{seed}.candidate_no_tensor_actions")
        if compare_variants and int(cand.get("own_city_count", 0)) < int(base.get("own_city_count", 0)):
            findings.append(f"seed{seed}.city_regression")
        if compare_variants:
            _third_city_gate(
                findings,
                seed,
                cand,
                base,
                max_lag=max_third_city_regression_turns,
            )
            _timing_gate(findings, seed, cand, base, "fourth_city_turn")
            _timing_gate(findings, seed, cand, base, "fifth_city_turn")
            _timing_gate(findings, seed, cand, base, "first_wonder_turn")
        if compare_variants and int(cand.get("wonder_count", 0)) < int(base.get("wonder_count", 0)):
            findings.append(f"seed{seed}.wonder_regression")
    if require_candidate:
        fourth_hits = int(comparison.get("candidate_fourth_city_seeds", 0) or 0)
        if fourth_hits < max(0, int(min_fourth_city_seeds)):
            findings.append(
                f"candidate_fourth_city_seeds_{fourth_hits}_below_{int(min_fourth_city_seeds)}"
            )
        wonder_hits = int(comparison.get("candidate_wonder_seeds", 0) or 0)
        if wonder_hits < max(0, int(min_wonder_seeds)):
            findings.append(
                f"candidate_wonder_seeds_{wonder_hits}_below_{int(min_wonder_seeds)}"
            )
    if compare_variants and float(comparison.get("mean_city_delta", 0.0)) <= 0.0 and float(
        comparison.get("mean_wonder_delta", 0.0)
    ) <= 0.0:
        findings.append("no_positive_mean_city_or_wonder_delta")
    return {"ok": not findings, "findings": findings}


def _third_city_gate(findings: List[str],
                     seed: Any,
                     cand: Mapping[str, Any],
                     base: Mapping[str, Any],
                     *,
                     max_lag: int) -> None:
    cand_turn = int(cand.get("third_city_turn", 0) or 0)
    base_turn = int(base.get("third_city_turn", 0) or 0)
    if not cand_turn:
        findings.append(f"seed{seed}.candidate_no_third_city")
        return
    if base_turn and cand_turn > base_turn + max(0, int(max_lag)):
        findings.append(f"seed{seed}.third_city_turn_regression")


def _timing_gate(findings: List[str], seed: Any, cand: Mapping[str, Any],
                 base: Mapping[str, Any], key: str) -> None:
    cand_turn = int(cand.get(key, 0) or 0)
    base_turn = int(base.get(key, 0) or 0)
    if base_turn and (not cand_turn or cand_turn > base_turn):
        findings.append(f"seed{seed}.{key}_regression")


def _row(report: Mapping[str, Any]) -> Dict[str, Any]:
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    queue_turn = (
        int(_stage2_metric(report, "stage2.settler.queue_turn") or 0)
        or int(_stage2_timing(report, "queue_turn") or 0)
        or _first_action_turn(report, "city", ("produce settlers",), min_city_count=3)
    )
    third_city_turn = _stage2_timing(report, "third_city_turn") or _first_city_turn(report, 3)
    fourth_city_turn = _stage2_timing(report, "fourth_city_turn") or _first_city_turn(report, 4)
    complete_turn = _stage2_timing(report, "complete_turn")
    return {
        "variant": str(report.get("stage2_variant") or ""),
        "mode": str(report.get("mode") or ""),
        "checkpoint": str(report.get("checkpoint") or ""),
        "seed": int(report.get("seed", 0) or 0),
        "ok": bool(report.get("ok")),
        "skipped": bool(report.get("skipped")),
        "timed_out": bool(report.get("timed_out")),
        "turn_end": int(report.get("turn_end", 0) or 0),
        "steps": int(report.get("steps", 0) or 0),
        "partial_growth_rows": int(report.get("partial_growth_rows", 0) or 0),
        "own_city_count": int(last.get("own_city_count", 0) or 0),
        "own_unit_count": int(last.get("own_unit_count", 0) or 0),
        "third_city_turn": third_city_turn,
        "fourth_city_turn": fourth_city_turn,
        "fifth_city_turn": _first_city_turn(report, 5),
        "wonder_count": _wonder_count(report),
        "first_wonder_turn": _first_wonder_turn(report),
        "post_third_settler_queue_turn": queue_turn,
        "post_third_settler_buy_turn": _first_action_turn(
            report, "city", ("buy production",), min_city_count=3),
        "city3_size_at_settler_queue": _stage2_metric(
            report, "stage2.city3.size_at_queue", timing_key="size_at_queue"),
        "settler_queue_to_complete_turns": _stage2_gap(
            report, "stage2.settler.queue_to_complete_turns", queue_turn, complete_turn),
        "settler_queue_to_fourth_city_turns": _stage2_gap(
            report, "stage2.settler.queue_to_fourth_city_turns", queue_turn, fourth_city_turn),
        "settler_complete_to_fourth_city_turns": _stage2_gap(
            report, "stage2.settler.complete_to_fourth_city_turns", complete_turn, fourth_city_turn),
        "queue_preservation_count": _metric(
            report, "governor.safety_abstain.preserve_current_queue"),
        "settlement_route_repair_count": _metric(
            report, "tensor.route_alignment_repaired.settlement_executor"),
        "source_totals": dict((report.get("interaction_summary") or {}).get("source_totals") or {}),
        "role_totals": dict((report.get("interaction_summary") or {}).get("role_totals") or {}),
        "action_summary": dict(report.get("action_summary") or {}),
        "checkpoint_loaded": _metric(report, "checkpoint.bc_executor.loaded"),
        "tensor_policy_actions": _source(report, "tensor_policy"),
        "trace_path": str(report.get("trace_path") or ""),
        "growth_trace_path": str(report.get("growth_trace_path") or ""),
        "heartbeat_path": str(report.get("heartbeat_path") or ""),
        "report_path": str(report.get("trace_path") or "").replace(".jsonl", ".json"),
    }


def _stage2_metric(report: Mapping[str, Any],
                   key: str,
                   *,
                   timing_key: str = "") -> float:
    for record in reversed(_trace_records(report)):
        metrics = record.get("stage2_metrics")
        if isinstance(metrics, Mapping) and key in metrics:
            try:
                return float(metrics.get(key) or 0.0)
            except (TypeError, ValueError):
                return 0.0
        if timing_key:
            timing = record.get("stage2_settler_timing")
            if isinstance(timing, Mapping) and timing_key in timing:
                try:
                    return float(timing.get(timing_key) or 0.0)
                except (TypeError, ValueError):
                    return 0.0
    metrics = (report.get("team_snapshot") or {}).get("metrics")
    if isinstance(metrics, Mapping) and key in metrics:
        try:
            return float(metrics.get(key) or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _stage2_timing(report: Mapping[str, Any], key: str) -> int:
    for record in reversed(_trace_records(report)):
        timing = record.get("stage2_settler_timing")
        if isinstance(timing, Mapping) and key in timing:
            try:
                return int(timing.get(key) or 0)
            except (TypeError, ValueError):
                return 0
    return 0


def _stage2_gap(report: Mapping[str, Any], metric_key: str, start: int, end: int) -> float:
    value = _stage2_metric(report, metric_key)
    if value:
        return value
    if start and end:
        return float(max(0, int(end) - int(start)))
    return 0.0


def _trace_records(report: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    records: List[Mapping[str, Any]] = []
    embedded = (report.get("team_snapshot") or {}).get("trace") or []
    records.extend(row for row in embedded if isinstance(row, Mapping))
    trace_path = str(report.get("trace_path") or "")
    if trace_path:
        path = Path(trace_path)
        if path.exists():
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    payload = json.loads(line)
                    if isinstance(payload, Mapping):
                        records.append(payload)
            except (OSError, json.JSONDecodeError):
                pass
    return records


def _first_city_turn(report: Mapping[str, Any], threshold: int) -> int:
    for row in report.get("per_turn") or []:
        if isinstance(row, Mapping) and int(row.get("own_city_count", 0) or 0) >= threshold:
            return int(row.get("turn", 0) or 0)
    return 0


def _first_action_turn(report: Mapping[str, Any],
                       ctrl_type: str,
                       action_terms: Iterable[str],
                       *,
                       min_city_count: int = 0) -> int:
    terms = tuple(str(term).lower().replace("_", " ") for term in action_terms)
    city_by_turn = {
        int(row.get("turn", 0) or 0): int(row.get("own_city_count", 0) or 0)
        for row in report.get("per_turn") or []
        if isinstance(row, Mapping)
    }
    for record in _trace_records(report):
        action = record.get("action") if isinstance(record.get("action"), Mapping) else {}
        if str(action.get("ctrl_type") or "") != str(ctrl_type):
            continue
        name = str(action.get("action_name") or "").lower().replace("_", " ")
        if not any(term in name for term in terms):
            continue
        turn = int(record.get("turn", 0) or 0)
        if min_city_count and city_by_turn.get(turn, 0) < int(min_city_count):
            continue
        return turn
    return 0


def _wonder_count(report: Mapping[str, Any]) -> int:
    score = report.get("game_results", {}).get("score", {}) if isinstance(report.get("game_results"), Mapping) else {}
    if isinstance(score, Mapping) and "wonders" in score:
        return int(score.get("wonders", 0) or 0)
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    last_count = int(last.get("wonders", last.get("wonder_count", 0)) or 0)
    if last_count:
        return last_count
    scorelog = _own_scorelog_player(report)
    if scorelog:
        wonders = scorelog.get("wonders")
        if isinstance(wonders, Mapping):
            return int(wonders.get("last", 0) or 0)
    return 0


def _metric(report: Mapping[str, Any], key: str) -> float:
    snapshot = report.get("team_snapshot")
    metrics = snapshot.get("metrics", {}) if isinstance(snapshot, Mapping) else {}
    return float(metrics.get(key, 0.0) or 0.0)


def _source(report: Mapping[str, Any], source: str) -> float:
    summary = report.get("interaction_summary")
    sources = summary.get("source_totals", {}) if isinstance(summary, Mapping) else {}
    return float(sources.get(source, 0.0) or 0.0)


def _first_wonder_turn(report: Mapping[str, Any]) -> int:
    for row in report.get("per_turn") or []:
        if isinstance(row, Mapping) and int(row.get("wonders", 0) or 0) > 0:
            return int(row.get("turn", 0) or 0)
    scorelog = _own_scorelog_player(report)
    if scorelog:
        wonders = scorelog.get("wonders")
        if isinstance(wonders, Mapping) and wonders.get("first_positive_turn"):
            return int(wonders.get("first_positive_turn") or 0)
    return int(report.get("turn_end", 0) or 0) if _wonder_count(report) > 0 else 0


def _own_scorelog_player(report: Mapping[str, Any]) -> Mapping[str, Any]:
    summary = report.get("scorelog_summary")
    if not isinstance(summary, Mapping) or not summary.get("available"):
        return {}
    players = summary.get("players")
    if not isinstance(players, list):
        return {}
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    own_id = last.get("my_player_id", 0)
    for player in players:
        if isinstance(player, Mapping) and str(player.get("player_id")) == str(own_id):
            return player
    return players[0] if players and isinstance(players[0], Mapping) else {}


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return float(mean(items)) if items else 0.0


def _error_report(args: argparse.Namespace, label: str, ckpt: str, exc: Exception) -> Dict[str, Any]:
    partial_rows = _load_partial_growth(args.growth_trace_out)
    last = partial_rows[-1] if partial_rows else {}
    source_counts = dict(last.get("source_counts") or {}) if isinstance(last, Mapping) else {}
    role_counts = dict(last.get("role_counts") or {}) if isinstance(last, Mapping) else {}
    metrics = {}
    if float(source_counts.get("tensor_policy", 0.0) or 0.0) > 0.0:
        # Partial timeout rows are written before final team_snapshot exists.
        # Tensor-policy actions prove the BC executor path was active.
        metrics["checkpoint.bc_executor.loaded"] = 1.0
    return {
        "mode": args.mode, "stage2_variant": label, "checkpoint": ckpt,
        "seed": args.seed, "ok": False, "errors": [repr(exc)],
        "timed_out": isinstance(exc, TimeoutError),
        "turn_end": int(last.get("turn", 0) or 0) if isinstance(last, Mapping) else 0,
        "steps": int(last.get("step", 0) or 0) + (1 if partial_rows else 0),
        "trace_path": args.trace_out,
        "growth_trace_path": args.growth_trace_out,
        "heartbeat_path": getattr(args, "heartbeat_out", None),
        "partial_growth_rows": len(partial_rows),
        "last": dict(last) if isinstance(last, Mapping) else {"own_city_count": 0, "own_unit_count": 0},
        "per_turn": partial_rows,
        "action_summary": _action_summary(partial_rows),
        "interaction_summary": {"source_totals": source_counts, "role_totals": role_counts},
        "team_snapshot": {"metrics": metrics},
    }


def _skipped_report(args: argparse.Namespace,
                    label: str,
                    ckpt: str,
                    reason: str) -> Dict[str, Any]:
    return {
        "mode": args.mode,
        "stage2_variant": label,
        "checkpoint": ckpt,
        "seed": args.seed,
        "ok": False,
        "skipped": True,
        "errors": [reason],
        "timed_out": False,
        "turn_end": 0,
        "steps": 0,
        "trace_path": args.trace_out,
        "growth_trace_path": args.growth_trace_out,
        "heartbeat_path": getattr(args, "heartbeat_out", None),
        "partial_growth_rows": 0,
        "last": {"own_city_count": 0, "own_unit_count": 0},
        "per_turn": [],
        "interaction_summary": {"source_totals": {}, "role_totals": {}},
        "team_snapshot": {"metrics": {}},
    }


def _load_partial_growth(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    trace = Path(path)
    if not trace.exists():
        return rows
    with trace.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", action="append", type=int, dest="seeds", default=None)
    parser.add_argument("--baseline-ckpt", default=DEFAULT_BASELINE_CKPT)
    parser.add_argument("--candidate-ckpt", default=DEFAULT_CANDIDATE_CKPT)
    parser.add_argument("--civs", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--model", default="qwen3.5:0.8b")
    parser.add_argument("--out-dir", default="traces/runs/live_multiciv")
    parser.add_argument("--prefix", default="stage2_bc_gate")
    parser.add_argument("--run-timeout-sec", type=float, default=540.0)
    parser.add_argument(
        "--reset-retries",
        type=int,
        default=1,
        help="Retry pre-observation reset/server failures on the next port.",
    )
    parser.add_argument("--min-fourth-city-seeds", type=int, default=1)
    parser.add_argument("--min-wonder-seeds", type=int, default=0)
    parser.add_argument("--max-third-city-regression-turns", type=int, default=2)
    parser.add_argument(
        "--variant",
        choices=("both", "baseline", "candidate"),
        default="both",
        help="Run both paired variants or one diagnostic variant only.",
    )
    parser.add_argument(
        "--client-port-base",
        type=int,
        default=None,
        help=(
            "Optional deterministic multiplayer port base. Each benchmark run "
            "uses base + run_index - 1, preventing killed timeout runs from "
            "poisoning the next paired variant through port reuse."
        ),
    )
    parser.add_argument(
        "--stop-after-timeout",
        action="store_true",
        help=(
            "Preserve the old fail-fast behavior. By default, timeout rows are "
            "kept as failures but the paired variant and later seeds still run "
            "so the benchmark produces useful candidate evidence."
        ),
    )
    parser.add_argument("--out", default="traces/diagnostics/stage2_bc_gate.json")
    args = parser.parse_args()
    report = run_stage2_bc_benchmark(
        seeds=args.seeds or [616, 717, 818],
        baseline_ckpt=args.baseline_ckpt,
        candidate_ckpt=args.candidate_ckpt,
        civs=args.civs,
        max_turns=args.max_turns,
        max_steps=args.max_steps,
        out_dir=args.out_dir,
        prefix=args.prefix,
        model=args.model,
        run_timeout_sec=args.run_timeout_sec,
        continue_after_timeout=not args.stop_after_timeout,
        client_port_base=args.client_port_base,
        reset_retries=args.reset_retries,
        min_fourth_city_seeds=args.min_fourth_city_seeds,
        min_wonder_seeds=args.min_wonder_seeds,
        max_third_city_regression_turns=args.max_third_city_regression_turns,
        variant=args.variant,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
