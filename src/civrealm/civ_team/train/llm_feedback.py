"""Build low-compute LLM improvement data from controlled workflow results.

This creates two artifacts:

* reflection memory for in-context improvement, inspired by Reflexion/Voyager;
* preference pairs for later DPO/RLAIF-style tuning of small strategist models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple


def build_feedback_dataset(report: Mapping[str, Any]) -> Dict[str, Any]:
    workflows = list(report.get("workflows", []))
    reflections = [_reflection_from_workflow(row) for row in workflows]
    preferences = [
        pair for row in workflows
        for pair in _preference_pairs_from_workflow(row)
    ]
    return {
        "kind": "civteam.llm_feedback_dataset.v1",
        "source_report_kind": report.get("kind"),
        "source_spec_path": report.get("spec_path"),
        "reflection_memory": [r for r in reflections if r],
        "preference_pairs": preferences,
        "counts": {
            "workflows": len(workflows),
            "reflection_memory": sum(1 for r in reflections if r),
            "preference_pairs": len(preferences),
        },
    }


def build_feedback_dataset_from_file(path: str | Path) -> Dict[str, Any]:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return build_feedback_dataset(report)


def write_feedback_jsonl(dataset: Mapping[str, Any],
                         *,
                         reflection_out: Optional[str | Path] = None,
                         preference_out: Optional[str | Path] = None) -> None:
    if reflection_out is not None:
        _write_jsonl(reflection_out, dataset.get("reflection_memory", []))
    if preference_out is not None:
        _write_jsonl(preference_out, dataset.get("preference_pairs", []))


def _reflection_from_workflow(workflow: Mapping[str, Any]) -> Dict[str, Any]:
    metrics = workflow.get("metrics") or {}
    event_counts = metrics.get("event_counts") or {}
    final_civs = metrics.get("final_civs") or {}
    relations = metrics.get("relations") or {}
    top_events = sorted(
        event_counts.items(),
        key=lambda item: (-int(item[1]), str(item[0])),
    )[:5]
    return {
        "workflow_id": workflow.get("id"),
        "backend": workflow.get("backend"),
        "ok": bool(workflow.get("ok")),
        "prompt_memory": _workflow_prompt(workflow),
        "sim_details": _compact_sim_details(metrics),
        "outcome_summary": {
            "top_events": dict(top_events),
            "relations": relations,
            "final_civs": final_civs,
        },
        "lesson": _lesson_from_metrics(workflow),
        "tags": ["controlled_workflow", "reflection", str(workflow.get("backend"))],
    }


def _compact_sim_details(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "turns": metrics.get("turns"),
        "event_counts": metrics.get("event_counts", {}),
        "action_counts_by_role": metrics.get("action_counts_by_role", {}),
        "role_coverage": metrics.get("role_coverage", {}),
        "relations": metrics.get("relations", {}),
        "final_scores": metrics.get("final_scores", {}),
        "final_civs": metrics.get("final_civs", {}),
        "legal_rate": metrics.get("legal_rate"),
        "source_counts": metrics.get("source_counts", {}),
    }


def _preference_pairs_from_workflow(workflow: Mapping[str, Any]) -> List[Dict[str, Any]]:
    metrics = workflow.get("metrics") or {}
    final_scores = metrics.get("final_scores") or {}
    if len(final_scores) < 2:
        return []
    ranked = sorted(
        ((str(civ), float(score)) for civ, score in final_scores.items()),
        key=lambda item: item[1],
        reverse=True,
    )
    winner, winner_score = ranked[0]
    loser, loser_score = ranked[-1]
    if winner_score == loser_score:
        return []
    final_civs = metrics.get("final_civs") or {}
    prompt = _workflow_prompt(workflow)
    return [{
        "workflow_id": workflow.get("id"),
        "prompt": prompt,
        "chosen": _strategy_response(winner, final_civs.get(winner, {})),
        "rejected": _strategy_response(loser, final_civs.get(loser, {})),
        "margin": winner_score - loser_score,
        "chosen_score": winner_score,
        "rejected_score": loser_score,
        "reason": (
            "Prefer the doctrine that produced stronger controlled-workflow "
            "score while satisfying role coverage and legality constraints."
        ),
        "tags": ["dpo", "workflow_preference", str(workflow.get("backend"))],
    }]


def _workflow_prompt(workflow: Mapping[str, Any]) -> Dict[str, Any]:
    metrics = workflow.get("metrics") or {}
    return {
        "task": "Choose a high-level civilization doctrine for this scenario.",
        "workflow_id": workflow.get("id"),
        "backend": workflow.get("backend"),
        "description": workflow.get("description"),
        "observed_events": metrics.get("event_counts", {}),
        "relations": metrics.get("relations", {}),
    }


def _strategy_response(civ_id: str, civ: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "civ_id": civ_id,
        "summary": {
            "cities": civ.get("cities"),
            "population": civ.get("population"),
            "military": civ.get("military"),
            "tech_count": civ.get("tech_count"),
            "gold_bucket": civ.get("gold_bucket"),
            "techs": civ.get("techs", []),
        },
        "directive": _directive_from_civ(civ),
    }


def _directive_from_civ(civ: Mapping[str, Any]) -> str:
    cities = _float(civ.get("cities", 0.0))
    military = _float(civ.get("military", 0.0))
    tech_count = _float(civ.get("tech_count", 0.0))
    gold_bucket = _float(civ.get("gold_bucket", 0.0))
    values: List[Tuple[str, float]] = [
        ("expand_and_connect", cities),
        ("deter_and_secure", military),
        ("compound_science", tech_count * 2.0),
        ("trade_and_accumulate", gold_bucket),
    ]
    return max(values, key=lambda item: item[1])[0]


def _lesson_from_metrics(workflow: Mapping[str, Any]) -> str:
    metrics = workflow.get("metrics") or {}
    event_counts = metrics.get("event_counts") or {}
    final_civs = metrics.get("final_civs") or {}
    if workflow.get("backend") == "extracted_freeciv":
        legal_rate = metrics.get("legal_rate", 0.0)
        return (
            f"Maintain exact Freeciv action grounding; observed legal_rate={legal_rate}."
        )
    dominant = max(event_counts, key=event_counts.get) if event_counts else "none"
    best = _best_civ(final_civs)
    return (
        f"Workflow passed with dominant event={dominant}; best civ={best}. "
        "Reuse the doctrine only when current state has similar role coverage, "
        "relations, and resource pressure."
    )


def _best_civ(final_civs: Mapping[str, Any]) -> str:
    if not final_civs:
        return "unknown"
    return max(
        final_civs,
        key=lambda cid: (
            _float(final_civs[cid].get("cities", 0.0))
            + _float(final_civs[cid].get("tech_count", 0.0))
            + _float(final_civs[cid].get("military", 0.0)) / 4.0
        ),
    )


def _write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workflow-report", required=True)
    parser.add_argument("--out", default="traces/training/llm_feedback_dataset.json")
    parser.add_argument("--reflection-jsonl",
                        default="traces/training/llm_reflection_memory.jsonl")
    parser.add_argument("--preference-jsonl",
                        default="traces/training/llm_preference_pairs.jsonl")
    args = parser.parse_args()
    dataset = build_feedback_dataset_from_file(args.workflow_report)
    Path(args.out).write_text(json.dumps(dataset, indent=2, default=str),
                              encoding="utf-8")
    write_feedback_jsonl(
        dataset,
        reflection_out=args.reflection_jsonl,
        preference_out=args.preference_jsonl,
    )
    print(json.dumps(dataset["counts"], indent=2, default=str))


if __name__ == "__main__":
    main()
