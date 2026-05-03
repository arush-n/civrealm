"""End-to-end architecture proof suite for CivTeam.

The suite combines cheap but meaningful evidence: trace audits, shared-state
proofs, handoff proofs, extracted-Freeciv replay, and civ-vs-civ arena matches.
It is designed to run within a small local budget before larger training runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from civrealm.civ_team import CivTeam
from civrealm.civ_team.architecture.agent_design import audit_trace_against_design
from civrealm.civ_team.architecture.handoff import summarize_handoffs
from civrealm.civ_team.architecture.information_flow import summarize_information_flow
from civrealm.civ_team.envs.civ_arena import (
    ROLE_ORDER,
    MultiCivArenaEnv,
    ScriptedArenaCivAgent,
    make_arena_scenario,
)
from civrealm.civ_team.envs.extracted_freeciv import (
    ExtractedFreecivSliceEnv,
    load_slices,
)
from civrealm.civ_team.runtime.observability.smoke_validator import load_trace_jsonl, validate_trace_records
from civrealm.civ_team.train.interaction_audit import audit_trace_records


DEFAULT_TRACE_PATHS = (
    "traces/runs/proofs/long_hybrid_civ_behavior_fixed_12t.jsonl",
    "traces/runs/proofs/env_boundary_probe_hybrid_5t.jsonl",
)
DEFAULT_BC_PROMOTION_REPORT = "traces/training/bc_third_city_promotion_report.json"
DEFAULT_BC_STAGE2_PROMOTION_REPORTS = (
    "traces/training/bc_stage2_promotion_report.json",
    "traces/training/bc/bc_stage2_promotion_report.json",
)
BC_MIN_MEAN_CITIES = 2.0
BC_MIN_MEAN_UNITS = 5.0
BC_MIN_THIRD_CITY_SEEDS = 2
BC_STAGE2_MIN_MEAN_CITIES = 3.5
BC_STAGE2_MIN_FOURTH_CITY_SEEDS = 1
BC_STAGE2_MIN_WONDER_SEEDS = 1


def run_trace_proof(path: str | Path) -> Dict[str, Any]:
    records = load_trace_jsonl(str(path))
    report: Dict[str, Any] = {"path": str(path), "record_count": len(records)}
    report["smoke"] = _safe(lambda: validate_trace_records(records))
    report["mechanistic"] = _safe(lambda: audit_trace_records(records))
    report["information_flow"] = summarize_information_flow(records)
    report["handoffs"] = summarize_handoffs(records)
    report["agent_design"] = audit_trace_against_design(records)
    report["ok"] = all(
        _ok(report[key])
        for key in ("smoke", "mechanistic", "information_flow", "handoffs", "agent_design")
    )
    return report


def run_extracted_slice_proof(path: str | Path,
                              *,
                              max_slices: Optional[int] = 24) -> Dict[str, Any]:
    slices = load_slices(path)
    if max_slices is not None:
        slices = slices[:max_slices]
    oracle = _run_extracted_oracle(slices)
    civteam = _run_extracted_civteam(slices)
    return {
        "path": str(path),
        "slices": len(slices),
        "oracle": oracle,
        "civteam": civteam,
        "ok": oracle["ok"] and civteam["legal_rate"] >= 0.95 and civteam["actions"] > 0,
    }


def run_arena_proofs(max_turns: int = 10) -> Dict[str, Any]:
    configs = [
        ("balanced_duel", "expansion", "military"),
        ("settler_race", "expansion", "balanced"),
        ("border_war", "military", "diplomacy"),
        ("balanced_duel", "science", "diplomacy"),
    ]
    matches = [
        _run_arena_match(scenario, a_style, b_style, max_turns=max_turns)
        for scenario, a_style, b_style in configs
    ]
    return {
        "matches": matches,
        "ok": all(match["ok"] for match in matches),
        "match_count": len(matches),
    }


def run_bc_promotion_regression_proof(
    report_path: str | Path = DEFAULT_BC_PROMOTION_REPORT,
    *,
    min_mean_cities: float = BC_MIN_MEAN_CITIES,
    min_mean_units: float = BC_MIN_MEAN_UNITS,
    min_third_city_seeds: int = BC_MIN_THIRD_CITY_SEEDS,
) -> Dict[str, Any]:
    """CI proof that the promoted BC executor still clears the third-city gate."""
    path = Path(report_path)
    if not path.exists():
        return {"ok": False, "path": str(path), "error": "missing_bc_promotion_report"}
    payload = json.loads(path.read_text(encoding="utf-8"))
    growth = payload.get("growth", {}) if isinstance(payload, Mapping) else {}
    candidate = growth.get("candidate", {}) if isinstance(growth, Mapping) else {}
    pairs = growth.get("pairs", []) if isinstance(growth, Mapping) else []
    mean_cities = float(candidate.get("mean_own_city_count", 0.0) or 0.0)
    mean_units = float(candidate.get("mean_own_unit_count", 0.0) or 0.0)
    third_city_hits = sum(
        1
        for pair in pairs
        if isinstance(pair, Mapping)
        and int((pair.get("candidate") or {}).get("own_city_count", 0) or 0) >= 3
    )
    findings: List[str] = []
    if payload.get("promote") is not True:
        findings.append("candidate_not_promoted")
    if payload.get("checkpoint_promoted") is not True:
        findings.append("checkpoint_not_promoted")
    if mean_cities < min_mean_cities:
        findings.append("mean_city_count_below_gate")
    if mean_units < min_mean_units:
        findings.append("mean_unit_count_below_gate")
    if third_city_hits < min_third_city_seeds:
        findings.append("third_city_seed_count_below_gate")
    return {
        "ok": not findings,
        "path": str(path),
        "checkpoint": str(payload.get("candidate_checkpoint") or ""),
        "mean_own_city_count": mean_cities,
        "mean_own_unit_count": mean_units,
        "third_city_hits": third_city_hits,
        "pairs": len(pairs),
        "gates": {
            "min_mean_cities": min_mean_cities,
            "min_mean_units": min_mean_units,
            "min_third_city_seeds": min_third_city_seeds,
        },
        "findings": findings,
    }


def run_bc_stage2_promotion_regression_proof(
    report_paths: str | Path | Sequence[str | Path] = DEFAULT_BC_STAGE2_PROMOTION_REPORTS,
    *,
    min_mean_cities: float = BC_STAGE2_MIN_MEAN_CITIES,
    min_fourth_city_seeds: int = BC_STAGE2_MIN_FOURTH_CITY_SEEDS,
    min_wonder_seeds: int = BC_STAGE2_MIN_WONDER_SEEDS,
) -> Dict[str, Any]:
    """Optional proof that a promoted Stage-2 BC executor clears its gate."""
    paths = _as_path_sequence(report_paths)
    path = next((item for item in paths if item.exists()), None)
    if path is None:
        return {
            "ok": True,
            "skipped": True,
            "paths": [str(item) for item in paths],
            "reason": "missing_bc_stage2_promotion_report",
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    growth = payload.get("growth", {}) if isinstance(payload, Mapping) else {}
    candidate = growth.get("candidate", {}) if isinstance(growth, Mapping) else {}
    pairs = growth.get("pairs", []) if isinstance(growth, Mapping) else []
    warnings = [str(item) for item in payload.get("warnings", [])]
    mean_cities = float(candidate.get("mean_own_city_count", 0.0) or 0.0)
    fourth_hits = sum(
        1
        for pair in pairs
        if isinstance(pair, Mapping)
        and _stage2_pair_hits(pair.get("candidate"), "fourth_city")
    )
    wonder_hits = sum(
        1
        for pair in pairs
        if isinstance(pair, Mapping)
        and _stage2_pair_hits(pair.get("candidate"), "first_wonder")
    )
    findings: List[str] = []
    if payload.get("promote") is not True:
        findings.append("candidate_not_promoted")
    if "checkpoint_promoted" in payload and payload.get("checkpoint_promoted") is not True:
        findings.append("checkpoint_not_promoted")
    if mean_cities < min_mean_cities:
        findings.append("mean_city_count_below_stage2_gate")
    if fourth_hits < min_fourth_city_seeds:
        findings.append("fourth_city_seed_count_below_gate")
    has_wonder_warning = any("wonder_seed_hits" in warning for warning in warnings)
    if wonder_hits < min_wonder_seeds and not has_wonder_warning:
        findings.append("missing_wonder_evidence_or_warning")
    return {
        "ok": not findings,
        "path": str(path),
        "checkpoint": str(payload.get("candidate_checkpoint") or ""),
        "mean_own_city_count": mean_cities,
        "fourth_city_hits": fourth_hits,
        "wonder_hits": wonder_hits,
        "warnings": warnings,
        "pairs": len(pairs),
        "gates": {
            "min_mean_cities": min_mean_cities,
            "min_fourth_city_seeds": min_fourth_city_seeds,
            "min_wonder_seeds": min_wonder_seeds,
        },
        "findings": findings,
    }


def run_full_proof_suite(trace_paths: Sequence[str | Path] = DEFAULT_TRACE_PATHS,
                         extracted_path: str | Path = "proof_of_concepts/extracted_freeciv/balanced_civ_24.json",
                         out: Optional[str | Path] = None,
                         *,
                         bc_promotion_report_path: str | Path = DEFAULT_BC_PROMOTION_REPORT,
                         bc_stage2_promotion_report_paths: str | Path | Sequence[str | Path] = DEFAULT_BC_STAGE2_PROMOTION_REPORTS) -> Dict[str, Any]:
    existing_traces = [Path(p) for p in trace_paths if Path(p).exists()]
    report = {
        "kind": "civteam.architecture_proof.v1",
        "traces": [run_trace_proof(path) for path in existing_traces],
        "extracted_freeciv": (
            run_extracted_slice_proof(extracted_path)
            if Path(extracted_path).exists()
            else {"ok": False, "error": f"missing {extracted_path}"}
        ),
        "arena": run_arena_proofs(),
        "bc_promotion_regression": run_bc_promotion_regression_proof(bc_promotion_report_path),
        "bc_stage2_promotion_regression": run_bc_stage2_promotion_regression_proof(
            bc_stage2_promotion_report_paths
        ),
    }
    report["ok"] = (
        bool(report["traces"])
        and all(item["ok"] for item in report["traces"])
        and report["extracted_freeciv"]["ok"]
        and report["arena"]["ok"]
        and report["bc_promotion_regression"]["ok"]
        and report["bc_stage2_promotion_regression"]["ok"]
    )
    if out is not None:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def _run_extracted_oracle(slices: Sequence[Any]) -> Dict[str, Any]:
    env = ExtractedFreecivSliceEnv(slices, strict=True)
    _obs, _info = env.reset()
    total = 0.0
    terminated = False
    for item in slices:
        _obs, reward, terminated, _truncated, _info = env.step(item.action_tuple())
        total += float(reward)
        if terminated:
            break
    return {
        "ok": terminated and not env.illegal_actions,
        "reward": total,
        "actions": len(env.actions_seen),
        "illegal_actions": len(env.illegal_actions),
    }


def _run_extracted_civteam(slices: Sequence[Any]) -> Dict[str, Any]:
    env = ExtractedFreecivSliceEnv(slices, strict=False)
    team = CivTeam(civ_id=0)
    obs, info = env.reset()
    total = 0.0
    terminated = False
    for _ in range(len(slices) + 8):
        action = team.act(obs, info)
        obs, reward, terminated, _truncated, info = env.step(action)
        total += float(reward)
        if terminated:
            break
    summary = {
        "type": "summary",
        "snapshot": team.snapshot(),
        "game_results": {"extracted": True},
    }
    trace_records = list(team.blackboard.interaction_trace) + [summary]
    smoke = _safe(lambda: validate_trace_records(trace_records, require_nonempty=True))
    actions = len(env.actions_seen) + len(env.illegal_actions)
    legal_rate = len(env.actions_seen) / max(actions, 1)
    return {
        "ok": terminated and legal_rate >= 0.95 and _ok(smoke),
        "terminated": terminated,
        "reward": total,
        "actions": actions,
        "legal_actions": len(env.actions_seen),
        "illegal_actions": len(env.illegal_actions),
        "legal_rate": legal_rate,
        "exact_match_rate": _exact_match_rate(env.actions_seen, slices),
        "trace_smoke": smoke,
        "source_counts": smoke.get("source_counts", {}) if isinstance(smoke, dict) else {},
    }


def _run_arena_match(scenario_id: str,
                     civ_a_style: str,
                     civ_b_style: str,
                     *,
                     max_turns: int) -> Dict[str, Any]:
    env = MultiCivArenaEnv(make_arena_scenario(scenario_id, max_turns=max_turns))
    trace = env.rollout({
        0: ScriptedArenaCivAgent(civ_a_style, source=f"civ0:{civ_a_style}"),
        1: ScriptedArenaCivAgent(civ_b_style, source=f"civ1:{civ_b_style}"),
    }, max_turns=max_turns)
    roles_by_civ = {0: set(), 1: set()}
    event_kinds: Dict[str, int] = {}
    for row in trace:
        for civ, actions in row.get("actions", {}).items():
            roles_by_civ[int(civ)].update(action["role"] for action in actions)
        for event in row.get("events", []):
            kind = str(event.get("kind"))
            event_kinds[kind] = event_kinds.get(kind, 0) + 1
    final_scores = trace[-1]["scores"] if trace else {}
    role_complete = all(roles == set(ROLE_ORDER) for roles in roles_by_civ.values())
    diverse_events = len(event_kinds) >= 5
    score_delta = abs(float(final_scores.get(0, 0.0)) - float(final_scores.get(1, 0.0)))
    coherent = _style_event_present(civ_a_style, event_kinds) and _style_event_present(civ_b_style, event_kinds)
    return {
        "scenario": scenario_id,
        "civ_a_style": civ_a_style,
        "civ_b_style": civ_b_style,
        "turns": len(trace),
        "final_scores": final_scores,
        "score_delta": score_delta,
        "event_kinds": event_kinds,
        "role_coverage": {str(k): sorted(v) for k, v in roles_by_civ.items()},
        "role_complete": role_complete,
        "diverse_events": diverse_events,
        "style_coherent_events": coherent,
        "ok": bool(trace) and role_complete and diverse_events and coherent,
    }


def _style_event_present(style: str, events: Mapping[str, int]) -> bool:
    if style == "expansion":
        return events.get("engineer", 0) > 0 or events.get("governor", 0) > 0
    if style == "military":
        return events.get("military", 0) > 0
    if style == "science":
        return events.get("science", 0) > 0
    if style == "diplomacy":
        return events.get("diplomacy", 0) > 0
    return sum(events.values()) > 0


def _as_path_sequence(value: str | Path | Sequence[str | Path]) -> Tuple[Path, ...]:
    if isinstance(value, (str, Path)):
        return (Path(value),)
    return tuple(Path(item) for item in value)


def _stage2_pair_hits(value: Any, milestone: str) -> bool:
    if not isinstance(value, Mapping):
        return False
    if milestone == "fourth_city":
        return (
            int(value.get("own_city_count", 0) or 0) >= 4
            or int(value.get("fourth_city_turn", 0) or 0) > 0
        )
    if milestone == "first_wonder":
        return (
            int(value.get("wonder_count", 0) or 0) >= 1
            or int(value.get("first_wonder_turn", 0) or 0) > 0
        )
    return False


def _exact_match_rate(actions_seen: Sequence[Tuple[str, Any, str]], slices: Sequence[Any]) -> float:
    if not slices:
        return 1.0
    matches = sum(
        1 for actual, expected in zip(actions_seen, slices)
        if actual == expected.action_tuple()
    )
    return matches / max(len(slices), 1)


def _safe(fn):
    try:
        return fn()
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}


def _ok(value: Any) -> bool:
    return isinstance(value, dict) and bool(value.get("ok"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", action="append", default=[])
    parser.add_argument("--extracted", default="proof_of_concepts/extracted_freeciv/balanced_civ_24.json")
    parser.add_argument("--bc-promotion-report", default=DEFAULT_BC_PROMOTION_REPORT)
    parser.add_argument("--bc-stage2-promotion-report", action="append", default=[])
    parser.add_argument("--out", default="traces/diagnostics/civteam_architecture_proof_report.json")
    args = parser.parse_args()

    traces = args.trace if args.trace else DEFAULT_TRACE_PATHS
    report = run_full_proof_suite(
        traces,
        args.extracted,
        args.out,
        bc_promotion_report_path=args.bc_promotion_report,
        bc_stage2_promotion_report_paths=(
            args.bc_stage2_promotion_report or DEFAULT_BC_STAGE2_PROMOTION_REPORTS
        ),
    )
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
