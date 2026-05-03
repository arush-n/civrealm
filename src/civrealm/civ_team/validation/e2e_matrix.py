"""Diverse end-to-end validation across live traces and small environments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from civrealm.civ_team.architecture.agent_design import audit_trace_against_design
from civrealm.civ_team.architecture.handoff import summarize_handoffs
from civrealm.civ_team.architecture.information_flow import summarize_information_flow
from civrealm.civ_team.runtime.observability.smoke_validator import (
    expectations_for_mode,
    load_trace_jsonl,
    validate_trace_records,
)
from civrealm.civ_team.train.interaction_audit import (
    InteractionAuditThresholds,
    audit_trace_records,
)
from civrealm.civ_team.validation.fallback_policy import audit_fallback_policy
from civrealm.civ_team.validation.proof_suite import (
    run_arena_proofs,
    run_extracted_slice_proof,
)


DEFAULT_LIVE_MATRIX = {
    "heuristic": "traces/runs/e2e/deep_e2e_heuristic_12t.jsonl",
    "nn_governor": "traces/runs/e2e/deep_e2e_nn_governor_10t.jsonl",
    "ollama_strategist": "traces/runs/e2e/deep_e2e_ollama_strategist_2b_6t_wait.jsonl",
    "ollama_full": "traces/runs/e2e/deep_e2e_ollama_full_2b_5t_science.jsonl",
    "hybrid": "traces/runs/e2e/deep_e2e_hybrid_2b_8t_wait.jsonl",
    "trained": "traces/runs/e2e/deep_e2e_trained_2b_6t_wait.jsonl",
}

DEFAULT_EXTRACTED = (
    "proof_of_concepts/extracted_freeciv/balanced_civ_24.json",
    "proof_of_concepts/extracted_freeciv/core_civ_24.json",
    "proof_of_concepts/extracted_freeciv/city_tensor_12.json",
    "proof_of_concepts/extracted_freeciv/diplomacy_3.json",
)


def run_live_trace_matrix(live_matrix: Mapping[str, str | Path] = DEFAULT_LIVE_MATRIX) -> Dict[str, Any]:
    rows = {}
    for mode, path in live_matrix.items():
        rows[mode] = run_mode_trace_audit(mode, path)
    return {
        "ok": bool(rows) and all(row["ok"] for row in rows.values()),
        "modes": rows,
        "mode_count": len(rows),
    }


def run_mode_trace_audit(mode: str, path: str | Path) -> Dict[str, Any]:
    records = load_trace_jsonl(str(path))
    expectations = expectations_for_mode(mode)
    smoke = _safe(lambda: validate_trace_records(records, **expectations))
    fallback = _safe(lambda: audit_fallback_policy(records, mode))
    mechanistic = _safe(lambda: audit_trace_records(records, _thresholds_for_mode(mode)))
    infoflow = summarize_information_flow(records)
    handoffs = summarize_handoffs(records)
    design = audit_trace_against_design(records)
    source_counts = smoke.get("source_counts", {}) if isinstance(smoke, dict) else {}
    metrics = smoke.get("metrics", {}) if isinstance(smoke, dict) else {}
    evidence = {
        "has_llm_goal": float(metrics.get("goal_source.llm", 0.0)) > 0.0,
        "has_tensor_actions": float(source_counts.get("tensor_policy", 0.0)) > 0.0,
        "has_llm_actions": float(source_counts.get("llm", 0.0)) > 0.0,
        "has_heuristic_actions": float(source_counts.get("heuristic", 0.0)) > 0.0,
    }
    return {
        "mode": mode,
        "path": str(path),
        "records": len(records),
        "smoke": smoke,
        "fallback_policy": fallback,
        "mechanistic": mechanistic,
        "information_flow": infoflow,
        "handoffs": handoffs,
        "agent_design": design,
        "evidence": evidence,
        "ok": all(_ok(x) for x in (smoke, fallback, mechanistic, infoflow, handoffs, design)),
    }


def run_diverse_e2e_report(live_matrix: Mapping[str, str | Path] = DEFAULT_LIVE_MATRIX,
                           extracted_paths: Sequence[str | Path] = DEFAULT_EXTRACTED,
                           *,
                           arena_turns: int = 16,
                           out: Optional[str | Path] = None) -> Dict[str, Any]:
    extracted = {
        str(path): run_extracted_slice_proof(path)
        for path in extracted_paths
        if Path(path).exists()
    }
    report = {
        "kind": "civteam.diverse_e2e_matrix.v1",
        "live": run_live_trace_matrix(live_matrix),
        "extracted": extracted,
        "arena": run_arena_proofs(max_turns=arena_turns),
    }
    report["ok"] = (
        report["live"]["ok"]
        and bool(extracted)
        and all(row["ok"] for row in extracted.values())
        and report["arena"]["ok"]
    )
    if out is not None:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def _thresholds_for_mode(mode: str) -> InteractionAuditThresholds:
    if mode in {"heuristic", "nn_governor"}:
        return InteractionAuditThresholds(
            min_required_category_coverage=0.45,
            min_command_updates=0,
        )
    if mode == "ollama_strategist":
        return InteractionAuditThresholds(
            min_required_category_coverage=0.45,
            min_command_updates=1,
        )
    return InteractionAuditThresholds(min_command_updates=1)


def _safe(fn):
    try:
        return fn()
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}


def _ok(value: Any) -> bool:
    return isinstance(value, dict) and bool(value.get("ok"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="traces/diagnostics/e2e_diverse_matrix_report.json")
    parser.add_argument("--arena-turns", type=int, default=16)
    args = parser.parse_args()

    report = run_diverse_e2e_report(arena_turns=args.arena_turns, out=args.out)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
