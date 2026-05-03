"""Controlled workflow scenarios for CivTeam architecture validation.

The specs are intentionally outcome-based. They define scenario setup and
doctrine-level expectations, but they do not prescribe exact action sequences.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from civrealm.civ_team import CivTeam
from civrealm.civ_team.envs.civ_arena import (
    ROLE_ORDER,
    MultiCivArenaEnv,
    ScriptedArenaCivAgent,
    make_arena_scenario,
    scenario_from_dict,
)
from civrealm.civ_team.envs.extracted_freeciv import (
    ExtractedFreecivSliceEnv,
    load_slices,
)
from civrealm.civ_team.runtime.observability.narration import NeutralScribe
from civrealm.civ_team.runtime.observability.smoke_validator import validate_trace_records


DEFAULT_WORKFLOW_SPEC = "proof_of_concepts/controlled_workflows/workflow_specs.json"


def load_workflow_specs(path: str | Path = DEFAULT_WORKFLOW_SPEC) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_workflow_suite(path: str | Path = DEFAULT_WORKFLOW_SPEC,
                       *,
                       out: Optional[str | Path] = None) -> Dict[str, Any]:
    payload = load_workflow_specs(path)
    workflows = payload.get("workflows", [])
    results = [run_workflow_spec(spec) for spec in workflows]
    report = {
        "kind": "civteam.controlled_workflow_report.v1",
        "spec_path": str(path),
        "workflow_count": len(results),
        "workflows": results,
        "ok": bool(results) and all(item["ok"] for item in results),
    }
    report["narrative"] = NeutralScribe().narrate_workflow_report(report)
    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def run_workflow_spec(spec: Mapping[str, Any]) -> Dict[str, Any]:
    backend = str(spec.get("backend", "arena"))
    if backend == "arena":
        return _run_arena_workflow(spec)
    if backend == "extracted_freeciv":
        return _run_extracted_workflow(spec)
    return {
        "id": spec.get("id", "unknown"),
        "backend": backend,
        "ok": False,
        "errors": [f"unsupported workflow backend {backend!r}"],
    }


def _run_arena_workflow(spec: Mapping[str, Any]) -> Dict[str, Any]:
    turns = int(spec.get("turns", 8))
    scenario = _arena_scenario(spec, turns)
    env = MultiCivArenaEnv(scenario)
    agents = {
        int(civ_id): ScriptedArenaCivAgent(
            str(style),
            source=f"workflow:{spec.get('id', 'arena')}:{civ_id}:{style}",
        )
        for civ_id, style in (spec.get("agents") or {}).items()
    }
    trace = env.rollout(agents, max_turns=turns)
    metrics = _arena_metrics(env, trace)
    errors = _evaluate_expectations(metrics, spec.get("expect", {}))
    return {
        "id": spec.get("id", "arena_workflow"),
        "backend": "arena",
        "scenario_id": scenario.scenario_id,
        "description": spec.get("description", scenario.description),
        "metrics": metrics,
        "errors": errors,
        "ok": not errors,
    }


def _run_extracted_workflow(spec: Mapping[str, Any]) -> Dict[str, Any]:
    path = Path(str(spec["path"]))
    max_steps = int(spec.get("max_steps", 64))
    slices = load_slices(path)
    if "max_slices" in spec:
        slices = slices[:int(spec["max_slices"])]
    env = ExtractedFreecivSliceEnv(slices, strict=False)
    team = CivTeam(civ_id=int(spec.get("civ_id", 0)))
    obs, info = env.reset()
    terminated = False
    total_reward = 0.0
    for _ in range(max_steps):
        action = team.act(obs, info)
        obs, reward, terminated, _truncated, info = env.step(action)
        if hasattr(team, "observe_reward"):
            team.observe_reward(reward, info)
        total_reward += float(reward)
        if terminated:
            break
    summary = {
        "type": "summary",
        "snapshot": team.snapshot(),
        "game_results": {"extracted": True, "reward": total_reward},
    }
    records = list(team.blackboard.interaction_trace) + [summary]
    smoke = _safe(lambda: validate_trace_records(records, require_nonempty=True))
    actions = len(env.actions_seen) + len(env.illegal_actions)
    metrics = {
        "path": str(path),
        "terminated": terminated,
        "actions": actions,
        "legal_actions": len(env.actions_seen),
        "illegal_actions": len(env.illegal_actions),
        "legal_rate": len(env.actions_seen) / max(actions, 1),
        "source_counts": (
            smoke.get("source_counts", {}) if isinstance(smoke, dict) else {}
        ),
        "smoke_ok": bool(isinstance(smoke, dict) and smoke.get("ok")),
        "reward": total_reward,
    }
    errors = _evaluate_expectations(metrics, spec.get("expect", {}))
    if not metrics["smoke_ok"]:
        errors.append(f"trace smoke failed: {smoke}")
    return {
        "id": spec.get("id", "extracted_workflow"),
        "backend": "extracted_freeciv",
        "description": spec.get("description", ""),
        "metrics": metrics,
        "errors": errors,
        "ok": not errors,
    }


def _arena_scenario(spec: Mapping[str, Any], turns: int):
    if "scenario" in spec:
        data = dict(spec["scenario"])
        data.setdefault("max_turns", turns)
        return scenario_from_dict(data)
    return make_arena_scenario(str(spec.get("scenario_id", "balanced_duel")),
                               max_turns=turns)


def _arena_metrics(env: MultiCivArenaEnv,
                   trace: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    event_counts: Dict[str, int] = {}
    action_counts_by_role: Dict[str, int] = {}
    source_counts: Dict[str, int] = {}
    role_coverage = {str(cid): set() for cid in env.civs}
    for row in trace:
        for event in row.get("events", []):
            kind = str(event.get("kind"))
            event_counts[kind] = event_counts.get(kind, 0) + 1
        for civ_id, actions in (row.get("actions") or {}).items():
            for action in actions:
                role = str(action.get("role"))
                source = str(action.get("source"))
                role_coverage.setdefault(str(civ_id), set()).add(role)
                action_counts_by_role[role] = action_counts_by_role.get(role, 0) + 1
                source_counts[source] = source_counts.get(source, 0) + 1
    final_scores = trace[-1].get("scores", {}) if trace else {}
    return {
        "turns": len(trace),
        "event_counts": event_counts,
        "action_counts_by_role": action_counts_by_role,
        "source_counts": source_counts,
        "role_coverage": {
            civ_id: sorted(roles) for civ_id, roles in role_coverage.items()
        },
        "role_complete": all(set(roles) == set(ROLE_ORDER)
                             for roles in role_coverage.values()),
        "final_scores": final_scores,
        "relations": {f"{a}:{b}": v for (a, b), v in env.relations.items()},
        "final_civs": {
            str(cid): {
                **civ.public_view(),
                "workers": civ.workers,
                "settlers": civ.settlers,
                "science": civ.science,
                "gold": civ.gold,
                "techs": list(civ.techs),
            }
            for cid, civ in env.civs.items()
        },
    }


def _evaluate_expectations(metrics: Mapping[str, Any],
                           expect: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if bool(expect.get("role_complete")) and not metrics.get("role_complete"):
        errors.append("expected every civ to exercise every role")
    if "min_turns" in expect and int(metrics.get("turns", 0)) < int(expect["min_turns"]):
        errors.append(f"turn count below expectation: {metrics.get('turns')}")
    if "min_actions" in expect and int(metrics.get("actions", 0)) < int(expect["min_actions"]):
        errors.append(f"action count below expectation: {metrics.get('actions')}")
    if "min_legal_rate" in expect and float(metrics.get("legal_rate", 0.0)) < float(expect["min_legal_rate"]):
        errors.append(f"legal rate below expectation: {metrics.get('legal_rate')}")
    errors.extend(_check_min_counts(metrics.get("event_counts", {}),
                                    expect.get("min_event_counts", {}),
                                    "event"))
    errors.extend(_check_min_counts(metrics.get("source_counts", {}),
                                    expect.get("min_source_counts", {}),
                                    "source"))
    errors.extend(_check_min_civ_fields(metrics.get("final_civs", {}),
                                        expect.get("min_final_civ", {})))
    errors.extend(_check_relation_bounds(metrics.get("relations", {}),
                                         expect.get("relation_bounds", {})))
    return errors


def _check_min_counts(actual: Mapping[str, Any],
                      expected: Mapping[str, Any],
                      label: str) -> list[str]:
    errors = []
    for key, threshold in expected.items():
        value = int(actual.get(key, 0))
        if value < int(threshold):
            errors.append(
                f"{label} {key!r} below expectation: {value} < {threshold}"
            )
    return errors


def _check_min_civ_fields(final_civs: Mapping[str, Any],
                          expected: Mapping[str, Any]) -> list[str]:
    errors = []
    for civ_id, fields in expected.items():
        civ = final_civs.get(str(civ_id), {})
        for field, threshold in fields.items():
            value = civ.get(field, 0)
            try:
                ok = float(value) >= float(threshold)
            except (TypeError, ValueError):
                ok = False
            if not ok:
                errors.append(
                    f"civ {civ_id} field {field!r} below expectation: "
                    f"{value} < {threshold}"
                )
    return errors


def _check_relation_bounds(relations: Mapping[str, Any],
                           expected: Mapping[str, Any]) -> list[str]:
    errors = []
    for key, bounds in expected.items():
        value = float(relations.get(key, 0.0))
        if "min" in bounds and value < float(bounds["min"]):
            errors.append(f"relation {key} below min: {value} < {bounds['min']}")
        if "max" in bounds and value > float(bounds["max"]):
            errors.append(f"relation {key} above max: {value} > {bounds['max']}")
    return errors


def _safe(fn):
    try:
        return fn()
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default=DEFAULT_WORKFLOW_SPEC)
    parser.add_argument("--out", default="traces/runs/workflows/controlled_workflow_report.json")
    args = parser.parse_args()
    report = run_workflow_suite(args.spec, out=args.out)
    print(json.dumps(report, indent=2, default=str))
    if not report["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
