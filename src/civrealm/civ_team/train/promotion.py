"""Promotion gates for CivTeam executor checkpoints.

Promotion is intentionally separate from training. A training run can create
many candidate checkpoints, but runtime defaults should only change after the
candidate passes offline BC metrics and live trace ownership checks.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field

from civrealm.civ_team.interaction import DecisionSource
from civrealm.civ_team.runtime.observability.smoke_validator import (
    load_trace_jsonl,
    validate_trace_records,
)
from civrealm.civ_team.validation.fallback_policy import audit_fallback_policy


class PromotionThresholds(BaseModel):
    """Minimum evidence required before a checkpoint can replace a default."""

    model_config = ConfigDict(extra="forbid")

    min_examples: int = 150
    min_action_accuracy: float = 0.45
    min_category_accuracy: float = 0.80
    min_top3_action_accuracy: float = 0.60
    min_validation_examples: int = 8
    min_validation_action_accuracy: float = 0.35
    min_validation_category_accuracy: float = 0.65
    min_live_traces: int = 3
    min_governor_actions: int = 0
    min_city_actions: int = 0
    min_city_growth_actions: int = 0
    require_live_trace: bool = True
    require_no_fallback_errors: bool = True
    require_growth_ok: bool = True
    require_no_growth_regression: bool = True
    require_growth_improvement: bool = True
    min_fourth_city_seeds: int = 1
    min_wonder_seeds: int = 1
    require_wonder_seed: bool = False
    max_third_city_regression_turns: int = 2


class TracePromotionCheck(BaseModel):
    """One live trace audit used by the promotion gate."""

    model_config = ConfigDict(extra="forbid")

    path: str
    mode: str
    smoke_ok: bool
    fallback_ok: bool
    errors: List[str] = Field(default_factory=list)
    action_count: int = 0
    source_counts: Dict[str, int] = Field(default_factory=dict)
    role_counts: Dict[str, int] = Field(default_factory=dict)
    ctrl_counts: Dict[str, int] = Field(default_factory=dict)
    tensor_agent_counts: Dict[str, int] = Field(default_factory=dict)


class PromotionReport(BaseModel):
    """Full candidate checkpoint promotion report."""

    model_config = ConfigDict(extra="forbid")

    promote: bool
    candidate_checkpoint: str = ""
    target_checkpoint: str = ""
    training_report_path: str
    thresholds: PromotionThresholds
    reasons: List[str] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    growth: Dict[str, Any] = Field(default_factory=dict)
    trace_checks: List[TracePromotionCheck] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


def evaluate_bc_promotion(training_report_path: str | Path,
                          *,
                          candidate_checkpoint: str | Path | None = None,
                          target_checkpoint: str | Path | None = None,
                          trace_paths: Optional[Iterable[str | Path]] = None,
                          trace_mode: str = "bc_executor",
                          candidate_growth_report: Any = None,
                          baseline_growth_report: Any = None,
                          thresholds: Optional[PromotionThresholds] = None
                          ) -> PromotionReport:
    """Evaluate whether a BC executor checkpoint is safe to promote."""

    thresholds = thresholds or PromotionThresholds()
    report_path = Path(training_report_path)
    training = json.loads(report_path.read_text(encoding="utf-8"))
    reasons: List[str] = []
    warnings: List[str] = []
    metrics = _training_metrics(training)
    _check_training_metrics(metrics, thresholds, reasons)

    trace_checks: List[TracePromotionCheck] = []
    paths = [Path(p) for p in (trace_paths or [])]
    if thresholds.require_live_trace and not paths:
        reasons.append("no live candidate trace was provided")
    if thresholds.require_live_trace and len(paths) < thresholds.min_live_traces:
        reasons.append(
            f"live_traces={len(paths)} below minimum {thresholds.min_live_traces}"
        )
    for path in paths:
        trace_checks.append(_check_trace(path, trace_mode))
    if thresholds.require_no_fallback_errors:
        for check in trace_checks:
            if not check.smoke_ok or not check.fallback_ok:
                reasons.extend(f"{check.path}: {error}" for error in check.errors)
            if check.source_counts.get(DecisionSource.TENSOR_POLICY, 0) <= 0:
                reasons.append(f"{check.path}: no tensor_policy actions observed")
            _check_trace_surface_counts(check, thresholds, reasons)
    growth = _growth_metrics(candidate_growth_report, baseline_growth_report)
    _check_growth_metrics(growth, thresholds, reasons)
    if metrics.get("objective_id") == "fourth_city_first_wonder":
        _check_stage2_growth_improvement(growth, thresholds, reasons)
        _check_stage2_milestone_counts(growth, thresholds, reasons, warnings)

    return PromotionReport(
        promote=not reasons,
        candidate_checkpoint=str(candidate_checkpoint or ""),
        target_checkpoint=str(target_checkpoint or ""),
        training_report_path=str(report_path),
        thresholds=thresholds,
        reasons=reasons,
        metrics=metrics,
        growth=growth,
        trace_checks=trace_checks,
        warnings=warnings,
    )


def maybe_promote_checkpoint(report: PromotionReport) -> bool:
    """Copy candidate checkpoint to target only when the report passes."""

    if not report.promote:
        return False
    if not report.candidate_checkpoint or not report.target_checkpoint:
        return False
    source = Path(report.candidate_checkpoint)
    target = Path(report.target_checkpoint)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return True


def _training_metrics(training: Mapping[str, Any]) -> Dict[str, Any]:
    validation = training.get("validation") if isinstance(training.get("validation"), Mapping) else {}
    return {
        "examples": int(training.get("examples", 0) or 0),
        "action_accuracy": float(training.get("action_accuracy", 0.0) or 0.0),
        "category_accuracy": float(training.get("category_accuracy", 0.0) or 0.0),
        "top3_action_accuracy": float(training.get("top3_action_accuracy", 0.0) or 0.0),
        "validation_examples": int(training.get("validation_examples", 0) or 0),
        "validation_action_accuracy": float(validation.get("action_accuracy", 0.0) or 0.0),
        "validation_category_accuracy": float(validation.get("category_accuracy", 0.0) or 0.0),
        "role_counts": dict(training.get("role_counts") or {}),
        "ctrl_counts": dict(training.get("ctrl_counts") or {}),
        "category_counts": dict(training.get("category_counts") or {}),
        "target_origin_counts": dict(training.get("target_origin_counts") or {}),
        "objective_id": training.get("objective_id"),
        "checkpoint_loaded": training.get("checkpoint_loaded"),
    }


def _check_training_metrics(metrics: Mapping[str, Any],
                            thresholds: PromotionThresholds,
                            reasons: List[str]) -> None:
    checks = (
        ("examples", metrics.get("examples", 0), thresholds.min_examples),
        ("action_accuracy", metrics.get("action_accuracy", 0.0), thresholds.min_action_accuracy),
        ("category_accuracy", metrics.get("category_accuracy", 0.0), thresholds.min_category_accuracy),
        ("top3_action_accuracy", metrics.get("top3_action_accuracy", 0.0), thresholds.min_top3_action_accuracy),
        ("validation_examples", metrics.get("validation_examples", 0), thresholds.min_validation_examples),
        ("validation_action_accuracy", metrics.get("validation_action_accuracy", 0.0), thresholds.min_validation_action_accuracy),
        ("validation_category_accuracy", metrics.get("validation_category_accuracy", 0.0), thresholds.min_validation_category_accuracy),
    )
    for name, observed, minimum in checks:
        if float(observed) < float(minimum):
            reasons.append(f"{name}={observed} below minimum {minimum}")


def _check_trace(path: Path, mode: str) -> TracePromotionCheck:
    errors: List[str] = []
    records = load_trace_jsonl(str(path))
    try:
        smoke = validate_trace_records(
            records,
            expect_sources=[DecisionSource.TENSOR_POLICY],
            expect_goal_sources=[DecisionSource.LLM],
        )
    except AssertionError as exc:
        smoke = {"ok": False, "errors": [str(exc)], "source_counts": {}, "actions": 0}
    fallback = audit_fallback_policy(records, mode)
    action_counts = _action_record_counts(records)
    errors.extend(smoke.get("errors") or [])
    errors.extend(fallback.get("errors") or [])
    return TracePromotionCheck(
        path=str(path),
        mode=mode,
        smoke_ok=bool(smoke.get("ok")),
        fallback_ok=bool(fallback.get("ok")),
        errors=[str(x) for x in errors],
        action_count=int(smoke.get("actions", 0) or 0),
        source_counts={str(k): int(v) for k, v in dict(smoke.get("source_counts") or {}).items()},
        role_counts=action_counts["role_counts"],
        ctrl_counts=action_counts["ctrl_counts"],
        tensor_agent_counts=action_counts["tensor_agent_counts"],
    )


def _action_record_counts(records: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, int]]:
    role_counts: Dict[str, int] = {}
    ctrl_counts: Dict[str, int] = {}
    tensor_agent_counts: Dict[str, int] = {}
    for row in records:
        if row.get("type") != "action":
            continue
        role = str(row.get("role") or "")
        if role:
            role_counts[role] = role_counts.get(role, 0) + 1
        action = row.get("action") if isinstance(row.get("action"), Mapping) else {}
        ctrl_type = str(action.get("ctrl_type") or "")
        if ctrl_type:
            ctrl_counts[ctrl_type] = ctrl_counts.get(ctrl_type, 0) + 1
        tensor_agent = _tensor_agent_from_action_record(row)
        if tensor_agent:
            tensor_agent_counts[tensor_agent] = tensor_agent_counts.get(tensor_agent, 0) + 1
    return {
        "role_counts": role_counts,
        "ctrl_counts": ctrl_counts,
        "tensor_agent_counts": tensor_agent_counts,
    }


def _tensor_agent_from_action_record(row: Mapping[str, Any]) -> str:
    for key in ("tensor_agent", "focused_tensor_agent"):
        if row.get(key):
            return str(row.get(key))
    for container_key in ("extra", "metadata"):
        container = row.get(container_key)
        if isinstance(container, Mapping):
            value = container.get("tensor_agent") or container.get("focused_tensor_agent")
            if value:
                return str(value)
    return ""


def _check_trace_surface_counts(check: TracePromotionCheck,
                                thresholds: PromotionThresholds,
                                reasons: List[str]) -> None:
    requirements = (
        ("governor actions", check.role_counts.get("governor", 0), thresholds.min_governor_actions),
        ("city actions", check.ctrl_counts.get("city", 0), thresholds.min_city_actions),
        (
            "city_growth_executor actions",
            check.tensor_agent_counts.get("city_growth_executor", 0),
            thresholds.min_city_growth_actions,
        ),
    )
    for label, observed, minimum in requirements:
        if int(minimum) > 0 and int(observed) < int(minimum):
            reasons.append(f"{check.path}: {label}={observed} below minimum {minimum}")


def _growth_metrics(candidate_path: Any,
                    baseline_path: Any) -> Dict[str, Any]:
    candidate_paths = _coerce_paths(candidate_path)
    baseline_paths = _coerce_paths(baseline_path)
    if not candidate_paths:
        return {}
    pairs = []
    baselines_by_seed = _growth_reports_by_seed(baseline_paths)
    for idx, candidate in enumerate(candidate_paths):
        candidate_report = _load_growth(candidate)
        baseline = _matching_baseline_path(candidate_report, baselines_by_seed)
        if baseline is None and idx < len(baseline_paths):
            baseline = baseline_paths[idx]
        baseline_report = _load_growth(baseline) if baseline is not None else {}
        pairs.append({
            "candidate_path": str(candidate),
            "baseline_path": str(baseline or ""),
            "candidate": _growth_edge(candidate_report),
            "baseline": _growth_edge(baseline_report) if baseline_report else {},
        })
    out: Dict[str, Any] = {
        "pairs": pairs,
        "candidate_runs": len(candidate_paths),
        "baseline_runs": len(baseline_paths),
    }
    if len(pairs) == 1:
        out.update({
            "candidate_path": pairs[0]["candidate_path"],
            "baseline_path": pairs[0]["baseline_path"],
            "candidate": pairs[0]["candidate"],
            "baseline": pairs[0]["baseline"],
        })
    else:
        out["candidate"] = _aggregate_growth_edges(row["candidate"] for row in pairs)
        out["baseline"] = _aggregate_growth_edges(
            row["baseline"] for row in pairs if row.get("baseline")
        )
    return out


def _coerce_paths(value: Any) -> List[Path]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [Path(value)]
    return [Path(path) for path in value]


def _load_growth(path: str | Path | None) -> Dict[str, Any]:
    if path is None:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _growth_reports_by_seed(paths: Iterable[Path]) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for path in paths:
        try:
            report = _load_growth(path)
        except Exception:
            continue
        seed = _growth_seed(report)
        if seed is not None:
            out[seed] = path
    return out


def _matching_baseline_path(candidate_report: Mapping[str, Any],
                            baselines_by_seed: Mapping[int, Path]) -> Path | None:
    seed = _growth_seed(candidate_report)
    if seed is None:
        return None
    return baselines_by_seed.get(seed)


def _growth_seed(report: Mapping[str, Any]) -> int | None:
    try:
        seed = report.get("seed")
        return int(seed) if seed is not None else None
    except (TypeError, ValueError):
        return None


def _growth_edge(report: Mapping[str, Any]) -> Dict[str, Any]:
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    own_city_count = int(last.get("own_city_count", 0) or 0)
    own_unit_count = int(last.get("own_unit_count", 0) or 0)
    third_city_turn = _first_city_count_turn(report, 3)
    fourth_city_turn = _first_city_count_turn(report, 4)
    fifth_city_turn = _first_city_count_turn(report, 5)
    wonder_count = _wonder_count(report)
    first_wonder_turn = _first_wonder_turn(report, wonder_count)
    return {
        "ok": bool(report.get("ok")),
        "turn_end": int(report.get("turn_end", 0) or 0),
        "own_city_count": own_city_count,
        "own_unit_count": own_unit_count,
        "expansion_asset_score": own_city_count * 3 + own_unit_count,
        "third_city_turn": third_city_turn,
        "third_city_reached": bool(third_city_turn),
        "fourth_city_turn": fourth_city_turn,
        "fourth_city_reached": bool(fourth_city_turn),
        "fifth_city_turn": fifth_city_turn,
        "fifth_city_reached": bool(fifth_city_turn),
        "wonder_count": wonder_count,
        "first_wonder_turn": first_wonder_turn,
        "first_wonder_reached": bool(first_wonder_turn),
        "observed_player_count_max": int(report.get("observed_player_count_max", 0) or 0),
        "observed_ai_count_max": int(report.get("observed_ai_count_max", 0) or 0),
    }


def _aggregate_growth_edges(edges: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = [dict(edge) for edge in edges if edge]
    if not rows:
        return {}
    numeric = (
        "turn_end",
        "own_city_count",
        "own_unit_count",
        "expansion_asset_score",
        "third_city_turn",
        "fourth_city_turn",
        "fifth_city_turn",
        "wonder_count",
        "first_wonder_turn",
        "observed_player_count_max",
        "observed_ai_count_max",
    )
    out: Dict[str, Any] = {
        "ok": all(bool(row.get("ok")) for row in rows),
        "runs": len(rows),
    }
    for key in numeric:
        values = [int(row.get(key, 0) or 0) for row in rows]
        out[key] = min(values)
        out[f"mean_{key}"] = sum(values) / max(len(values), 1)
    out["third_city_reached_runs"] = sum(1 for row in rows if row.get("third_city_reached"))
    out["fourth_city_reached_runs"] = sum(1 for row in rows if row.get("fourth_city_reached"))
    out["first_wonder_reached_runs"] = sum(1 for row in rows if row.get("first_wonder_reached"))
    return out


def _check_growth_metrics(growth: Mapping[str, Any],
                          thresholds: PromotionThresholds,
                          reasons: List[str]) -> None:
    if not growth:
        return
    pairs = growth.get("pairs") if isinstance(growth.get("pairs"), list) else []
    if pairs:
        improved = False
        for row in pairs:
            if not isinstance(row, Mapping):
                continue
            candidate = row.get("candidate") if isinstance(row.get("candidate"), Mapping) else {}
            baseline = row.get("baseline") if isinstance(row.get("baseline"), Mapping) else {}
            prefix = row.get("candidate_path") or "candidate"
            _check_one_growth_pair(candidate, baseline, thresholds, reasons, prefix=str(prefix))
            improved = improved or _growth_improved(candidate, baseline)
        if thresholds.require_growth_improvement and not improved:
            reasons.append("no live growth improvement over baseline")
        return
    candidate = growth.get("candidate") if isinstance(growth.get("candidate"), Mapping) else {}
    baseline = growth.get("baseline") if isinstance(growth.get("baseline"), Mapping) else {}
    _check_one_growth_pair(candidate, baseline, thresholds, reasons, prefix="candidate")
    if (
        thresholds.require_growth_improvement
        and baseline
        and not _growth_improved(candidate, baseline)
    ):
        reasons.append("no live growth improvement over baseline")


def _check_stage2_growth_improvement(growth: Mapping[str, Any],
                                     thresholds: PromotionThresholds,
                                     reasons: List[str]) -> None:
    """Require Stage-2 candidates to improve city/wonder milestones, not only units."""
    if not thresholds.require_growth_improvement or not growth:
        return
    pairs = growth.get("pairs") if isinstance(growth.get("pairs"), list) else []
    if not pairs:
        candidate = growth.get("candidate") if isinstance(growth.get("candidate"), Mapping) else {}
        baseline = growth.get("baseline") if isinstance(growth.get("baseline"), Mapping) else {}
        improved = _stage2_city_or_wonder_improved(candidate, baseline)
    else:
        improved = any(
            _stage2_city_or_wonder_improved(
                row.get("candidate") if isinstance(row.get("candidate"), Mapping) else {},
                row.get("baseline") if isinstance(row.get("baseline"), Mapping) else {},
            )
            for row in pairs
            if isinstance(row, Mapping)
        )
    if not improved:
        reasons.append(
            "no fourth-city/wonder improvement over baseline for fourth_city_first_wonder objective"
        )


def _check_stage2_milestone_counts(growth: Mapping[str, Any],
                                   thresholds: PromotionThresholds,
                                   reasons: List[str],
                                   warnings: List[str]) -> None:
    """Gate Stage-2 by seed-level milestones while keeping wonder soft by default."""
    if not growth:
        return
    pairs = growth.get("pairs") if isinstance(growth.get("pairs"), list) else []
    if pairs:
        candidate_rows = [
            row.get("candidate") if isinstance(row, Mapping) and isinstance(row.get("candidate"), Mapping) else {}
            for row in pairs
        ]
        baseline_rows = [
            row.get("baseline") if isinstance(row, Mapping) and isinstance(row.get("baseline"), Mapping) else {}
            for row in pairs
        ]
    else:
        candidate_rows = [
            growth.get("candidate") if isinstance(growth.get("candidate"), Mapping) else {}
        ]
        baseline_rows = [
            growth.get("baseline") if isinstance(growth.get("baseline"), Mapping) else {}
        ]
    fourth_hits = sum(1 for row in candidate_rows if _candidate_hit(row, "fourth_city"))
    wonder_hits = sum(1 for row in candidate_rows if _candidate_hit(row, "first_wonder"))
    if fourth_hits < int(thresholds.min_fourth_city_seeds):
        reasons.append(
            f"fourth_city_seed_hits={fourth_hits} below minimum "
            f"{thresholds.min_fourth_city_seeds}"
        )
    if wonder_hits < int(thresholds.min_wonder_seeds):
        message = (
            f"wonder_seed_hits={wonder_hits} below target "
            f"{thresholds.min_wonder_seeds}"
        )
        if thresholds.require_wonder_seed:
            reasons.append(message)
        else:
            warnings.append(message)
    max_lag = int(thresholds.max_third_city_regression_turns)
    for idx, (candidate, baseline) in enumerate(zip(candidate_rows, baseline_rows), start=1):
        candidate_third = int(candidate.get("third_city_turn", 0) or 0)
        baseline_third = int(baseline.get("third_city_turn", 0) or 0)
        if not baseline_third:
            continue
        if not candidate_third:
            reasons.append(f"seed{idx}: missed third city reached by baseline turn {baseline_third}")
        elif candidate_third > baseline_third + max_lag:
            reasons.append(
                f"seed{idx}: third_city_turn={candidate_third} more than "
                f"{max_lag} turns later than baseline {baseline_third}"
            )


def _candidate_hit(row: Mapping[str, Any], milestone: str) -> bool:
    if milestone == "fourth_city":
        return bool(row.get("fourth_city_reached")) or int(row.get("own_city_count", 0) or 0) >= 4
    if milestone == "first_wonder":
        return bool(row.get("first_wonder_reached")) or int(row.get("wonder_count", 0) or 0) >= 1
    return False


def _stage2_city_or_wonder_improved(candidate: Mapping[str, Any],
                                    baseline: Mapping[str, Any]) -> bool:
    candidate_city = int(candidate.get("own_city_count", 0) or 0)
    baseline_city = int(baseline.get("own_city_count", 0) or 0)
    candidate_fourth = int(candidate.get("fourth_city_turn", 0) or 0)
    baseline_fourth = int(baseline.get("fourth_city_turn", 0) or 0)
    candidate_wonders = int(candidate.get("wonder_count", 0) or 0)
    baseline_wonders = int(baseline.get("wonder_count", 0) or 0)
    candidate_first_wonder = int(candidate.get("first_wonder_turn", 0) or 0)
    baseline_first_wonder = int(baseline.get("first_wonder_turn", 0) or 0)
    return (
        candidate_city > baseline_city
        or (candidate_fourth > 0 and (not baseline_fourth or candidate_fourth < baseline_fourth))
        or candidate_wonders > baseline_wonders
        or (
            candidate_first_wonder > 0
            and (not baseline_first_wonder or candidate_first_wonder < baseline_first_wonder)
        )
    )


def _check_one_growth_pair(candidate: Mapping[str, Any],
                           baseline: Mapping[str, Any],
                           thresholds: PromotionThresholds,
                           reasons: List[str],
                           *,
                           prefix: str) -> None:
    if thresholds.require_growth_ok and not candidate.get("ok"):
        reasons.append(f"{prefix}: candidate growth report is not ok")
    if not thresholds.require_no_growth_regression or not baseline:
        return
    # In step-capped live gates, a stronger executor can spend the same step
    # budget on more legal actions and therefore end on an earlier game turn.
    # Use outcome and milestone timing for regression checks, not raw turn_end.
    for key in ("own_city_count", "expansion_asset_score"):
        observed = int(candidate.get(key, 0) or 0)
        expected = int(baseline.get(key, 0) or 0)
        if observed < expected:
            reasons.append(f"{prefix}: growth {key}={observed} below baseline {expected}")
    if int(candidate.get("own_city_count", 0) or 0) <= int(baseline.get("own_city_count", 0) or 0):
        observed_units = int(candidate.get("own_unit_count", 0) or 0)
        expected_units = int(baseline.get("own_unit_count", 0) or 0)
        if observed_units < expected_units:
            reasons.append(
                f"{prefix}: growth own_unit_count={observed_units} below baseline {expected_units}"
            )
        observed_third_city = int(candidate.get("third_city_turn", 0) or 0)
        expected_third_city = int(baseline.get("third_city_turn", 0) or 0)
        if expected_third_city and not observed_third_city:
            reasons.append(f"{prefix}: missed third city reached by baseline turn {expected_third_city}")
        elif expected_third_city and observed_third_city > expected_third_city:
            reasons.append(
                f"{prefix}: third_city_turn={observed_third_city} later than baseline {expected_third_city}"
            )
        observed_fourth_city = int(candidate.get("fourth_city_turn", 0) or 0)
        expected_fourth_city = int(baseline.get("fourth_city_turn", 0) or 0)
        if expected_fourth_city and not observed_fourth_city:
            reasons.append(f"{prefix}: missed fourth city reached by baseline turn {expected_fourth_city}")
        elif expected_fourth_city and observed_fourth_city > expected_fourth_city:
            reasons.append(
                f"{prefix}: fourth_city_turn={observed_fourth_city} later than baseline {expected_fourth_city}"
            )
        observed_fifth_city = int(candidate.get("fifth_city_turn", 0) or 0)
        expected_fifth_city = int(baseline.get("fifth_city_turn", 0) or 0)
        if expected_fifth_city and not observed_fifth_city:
            reasons.append(f"{prefix}: missed fifth city reached by baseline turn {expected_fifth_city}")
        elif expected_fifth_city and observed_fifth_city > expected_fifth_city:
            reasons.append(
                f"{prefix}: fifth_city_turn={observed_fifth_city} later than baseline {expected_fifth_city}"
            )
    observed_wonders = int(candidate.get("wonder_count", 0) or 0)
    expected_wonders = int(baseline.get("wonder_count", 0) or 0)
    if observed_wonders < expected_wonders:
        reasons.append(
            f"{prefix}: wonder_count={observed_wonders} below baseline {expected_wonders}"
        )
    observed_first_wonder = int(candidate.get("first_wonder_turn", 0) or 0)
    expected_first_wonder = int(baseline.get("first_wonder_turn", 0) or 0)
    if expected_first_wonder and not observed_first_wonder:
        reasons.append(f"{prefix}: missed first wonder reached by baseline turn {expected_first_wonder}")
    elif expected_first_wonder and observed_first_wonder > expected_first_wonder:
        reasons.append(
            f"{prefix}: first_wonder_turn={observed_first_wonder} later than baseline {expected_first_wonder}"
        )


def _growth_improved(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> bool:
    if not baseline:
        return False
    candidate_city = int(candidate.get("own_city_count", 0) or 0)
    baseline_city = int(baseline.get("own_city_count", 0) or 0)
    candidate_assets = int(candidate.get("expansion_asset_score", 0) or 0)
    baseline_assets = int(baseline.get("expansion_asset_score", 0) or 0)
    candidate_third_city = int(candidate.get("third_city_turn", 0) or 0)
    baseline_third_city = int(baseline.get("third_city_turn", 0) or 0)
    candidate_fourth_city = int(candidate.get("fourth_city_turn", 0) or 0)
    baseline_fourth_city = int(baseline.get("fourth_city_turn", 0) or 0)
    candidate_fifth_city = int(candidate.get("fifth_city_turn", 0) or 0)
    baseline_fifth_city = int(baseline.get("fifth_city_turn", 0) or 0)
    candidate_wonders = int(candidate.get("wonder_count", 0) or 0)
    baseline_wonders = int(baseline.get("wonder_count", 0) or 0)
    candidate_first_wonder = int(candidate.get("first_wonder_turn", 0) or 0)
    baseline_first_wonder = int(baseline.get("first_wonder_turn", 0) or 0)
    faster_third_city = (
        candidate_city >= 3
        and baseline_city >= 3
        and candidate_third_city > 0
        and baseline_third_city > 0
        and candidate_third_city < baseline_third_city
    )
    faster_fourth_city = (
        candidate_city >= 4
        and baseline_city >= 4
        and candidate_fourth_city > 0
        and baseline_fourth_city > 0
        and candidate_fourth_city < baseline_fourth_city
    )
    faster_fifth_city = (
        candidate_city >= 5
        and baseline_city >= 5
        and candidate_fifth_city > 0
        and baseline_fifth_city > 0
        and candidate_fifth_city < baseline_fifth_city
    )
    faster_first_wonder = (
        candidate_wonders >= 1
        and baseline_wonders >= 1
        and candidate_first_wonder > 0
        and baseline_first_wonder > 0
        and candidate_first_wonder < baseline_first_wonder
    )
    return (
        candidate_city > baseline_city
        or candidate_assets > baseline_assets
        or faster_third_city
        or faster_fourth_city
        or faster_fifth_city
        or candidate_wonders > baseline_wonders
        or faster_first_wonder
    )


def _first_city_count_turn(report: Mapping[str, Any], threshold: int) -> int:
    per_turn = report.get("per_turn") if isinstance(report.get("per_turn"), list) else []
    for row in per_turn:
        if not isinstance(row, Mapping):
            continue
        try:
            city_count = int(row.get("own_city_count", 0) or 0)
        except (TypeError, ValueError):
            city_count = 0
        if city_count >= threshold:
            try:
                return int(row.get("turn", 0) or 0)
            except (TypeError, ValueError):
                return 0
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    try:
        final_city_count = int(last.get("own_city_count", 0) or 0)
    except (TypeError, ValueError):
        final_city_count = 0
    if final_city_count >= threshold:
        try:
            return int(report.get("turn_end", 0) or 0)
        except (TypeError, ValueError):
            return 0
    return 0


def _wonder_count(report: Mapping[str, Any]) -> int:
    score = _game_score(report)
    if "wonders" in score:
        try:
            return int(score.get("wonders", 0) or 0)
        except (TypeError, ValueError):
            return 0
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    for key in ("wonder_count", "wonders"):
        if key in last:
            try:
                return int(last.get(key, 0) or 0)
            except (TypeError, ValueError):
                return 0
    row = _own_scorelog_player(report)
    wonders = row.get("wonders") if isinstance(row.get("wonders"), Mapping) else {}
    try:
        return int(wonders.get("last", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _first_wonder_turn(report: Mapping[str, Any], wonder_count: int) -> int:
    for row in report.get("per_turn") or []:
        if not isinstance(row, Mapping):
            continue
        for key in ("wonder_count", "wonders"):
            try:
                if int(row.get(key, 0) or 0) > 0:
                    return int(row.get("turn", 0) or 0)
            except (TypeError, ValueError):
                continue
    row = _own_scorelog_player(report)
    wonders = row.get("wonders") if isinstance(row.get("wonders"), Mapping) else {}
    try:
        turn = int(wonders.get("first_positive_turn", 0) or 0)
    except (TypeError, ValueError):
        turn = 0
    if turn:
        return turn
    if wonder_count > 0:
        try:
            return int(report.get("turn_end", 0) or 0)
        except (TypeError, ValueError):
            return 0
    return 0


def _game_score(report: Mapping[str, Any]) -> Dict[str, Any]:
    game_results = report.get("game_results")
    if not isinstance(game_results, Mapping):
        return {}
    score = game_results.get("score")
    return dict(score) if isinstance(score, Mapping) else {}


def _own_scorelog_player(report: Mapping[str, Any]) -> Dict[str, Any]:
    summary = report.get("scorelog_summary")
    if not isinstance(summary, Mapping):
        return {}
    players = summary.get("players")
    if not isinstance(players, list):
        return {}
    my_player_id = None
    last = report.get("last") if isinstance(report.get("last"), Mapping) else {}
    if "my_player_id" in last:
        my_player_id = last.get("my_player_id")
    for row in players:
        if not isinstance(row, Mapping):
            continue
        if my_player_id is not None and str(row.get("player_id")) == str(my_player_id):
            return dict(row)
    for row in players:
        if isinstance(row, Mapping) and str(row.get("player_id")) == "0":
            return dict(row)
    return dict(players[0]) if players and isinstance(players[0], Mapping) else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-report", required=True)
    parser.add_argument("--candidate-ckpt", default="")
    parser.add_argument("--target-ckpt", default="")
    parser.add_argument("--trace", action="append", default=[])
    parser.add_argument("--trace-mode", default="bc_executor")
    parser.add_argument("--candidate-growth-report", action="append", default=[])
    parser.add_argument("--baseline-growth-report", action="append", default=[])
    parser.add_argument("--min-examples", type=int, default=PromotionThresholds().min_examples)
    parser.add_argument("--min-action-accuracy", type=float, default=PromotionThresholds().min_action_accuracy)
    parser.add_argument("--min-category-accuracy", type=float, default=PromotionThresholds().min_category_accuracy)
    parser.add_argument("--min-top3-action-accuracy", type=float, default=PromotionThresholds().min_top3_action_accuracy)
    parser.add_argument("--min-validation-examples", type=int, default=PromotionThresholds().min_validation_examples)
    parser.add_argument("--min-validation-action-accuracy", type=float, default=PromotionThresholds().min_validation_action_accuracy)
    parser.add_argument("--min-validation-category-accuracy", type=float, default=PromotionThresholds().min_validation_category_accuracy)
    parser.add_argument("--min-live-traces", type=int, default=PromotionThresholds().min_live_traces)
    parser.add_argument("--min-governor-actions", type=int, default=PromotionThresholds().min_governor_actions)
    parser.add_argument("--min-city-actions", type=int, default=PromotionThresholds().min_city_actions)
    parser.add_argument("--min-city-growth-actions", type=int, default=PromotionThresholds().min_city_growth_actions)
    parser.add_argument("--min-fourth-city-seeds", type=int, default=PromotionThresholds().min_fourth_city_seeds)
    parser.add_argument("--min-wonder-seeds", type=int, default=PromotionThresholds().min_wonder_seeds)
    parser.add_argument("--require-wonder-seed", action="store_true")
    parser.add_argument(
        "--max-third-city-regression-turns",
        type=int,
        default=PromotionThresholds().max_third_city_regression_turns,
    )
    parser.add_argument("--allow-no-growth-improvement", action="store_true")
    parser.add_argument("--promote-if-pass", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    thresholds = PromotionThresholds(
        min_examples=args.min_examples,
        min_action_accuracy=args.min_action_accuracy,
        min_category_accuracy=args.min_category_accuracy,
        min_top3_action_accuracy=args.min_top3_action_accuracy,
        min_validation_examples=args.min_validation_examples,
        min_validation_action_accuracy=args.min_validation_action_accuracy,
        min_validation_category_accuracy=args.min_validation_category_accuracy,
        min_live_traces=args.min_live_traces,
        min_governor_actions=args.min_governor_actions,
        min_city_actions=args.min_city_actions,
        min_city_growth_actions=args.min_city_growth_actions,
        min_fourth_city_seeds=args.min_fourth_city_seeds,
        min_wonder_seeds=args.min_wonder_seeds,
        require_wonder_seed=args.require_wonder_seed,
        max_third_city_regression_turns=args.max_third_city_regression_turns,
        require_growth_improvement=not args.allow_no_growth_improvement,
    )
    report = evaluate_bc_promotion(
        args.training_report,
        candidate_checkpoint=args.candidate_ckpt,
        target_checkpoint=args.target_ckpt,
        trace_paths=args.trace,
        trace_mode=args.trace_mode,
        candidate_growth_report=args.candidate_growth_report,
        baseline_growth_report=args.baseline_growth_report,
        thresholds=thresholds,
    )
    promoted = maybe_promote_checkpoint(report) if args.promote_if_pass else False
    payload = report.model_dump(mode="json")
    payload["checkpoint_promoted"] = promoted
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
