"""Analyze Stage-2 fourth-settler queue, completion, and founding latency."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping

from civrealm.civ_team.train.stage2_settler_model import (
    RunTimeline,
    finalize_timeline,
    summarize_timelines,
)
from civrealm.civ_team.train.stage2_settler_report import (
    city_food_surplus,
    float_or_none,
    is_settler,
    iter_jsonl,
    merge_report_metrics,
    normalize_action_text,
    record_city_count,
    safe_int,
)


def analyze_stage2_settler_latency(dataset: str | Path) -> Dict[str, Any]:
    timelines: Dict[str, RunTimeline] = {}
    for row in iter_jsonl(Path(dataset)):
        report = str(row.get("stage_source_report") or row.get("source_report") or "")
        if not report:
            continue
        trace = str(row.get("stage_source_trace") or row.get("source_trace") or "")
        timeline = timelines.setdefault(report, RunTimeline(report=report, trace=trace))
        timeline.rows += 1
        if trace and not timeline.trace:
            timeline.trace = trace
        _merge_stage_metrics(timeline, row)
        _update_from_action(timeline, row)

    for timeline in timelines.values():
        merge_report_metrics(timeline)
        finalize_timeline(timeline)

    rows = [
        timeline.as_dict()
        for timeline in sorted(timelines.values(), key=lambda item: item.report)
    ]
    return {
        "kind": "civteam.stage2_settler_latency.v1",
        "dataset": str(dataset),
        "run_count": len(rows),
        "summary": summarize_timelines(rows),
        "runs": rows,
    }


def _update_from_action(timeline: RunTimeline, row: Mapping[str, Any]) -> None:
    action = row.get("action") if isinstance(row.get("action"), Mapping) else {}
    actor = row.get("actor_context") if isinstance(row.get("actor_context"), Mapping) else {}
    ctrl = str(action.get("ctrl_type") or "")
    name = normalize_action_text(action.get("action_name"))
    actor_id = str(action.get("actor_id") or "")
    turn = safe_int(row.get("turn"))
    city_count = safe_int(actor.get("city_count")) or record_city_count(row)
    target_floor = _target_city_floor(row, actor)

    if ctrl == "unit" and is_settler(actor):
        _update_settler_completion(timeline, actor_id, turn)
    if ctrl == "unit" and "build city" in name:
        _update_found_city_action(timeline, actor_id, city_count, turn)
    if _is_post_third_city_queue_action(timeline, row, ctrl, name, turn, city_count, target_floor):
        _record_city3_settler_queue(timeline, row, action, actor, turn)


def _update_settler_completion(timeline: RunTimeline, actor_id: str, turn: int) -> None:
    if not timeline.city3_settler_queue_turn:
        timeline.pre_queue_settler_actor_ids.add(actor_id)
    elif (
        not timeline.inferred_settler_complete_turn
        and actor_id
        and actor_id not in timeline.pre_queue_settler_actor_ids
    ):
        timeline.inferred_settler_complete_turn = turn
        timeline.inferred_settler_actor_id = actor_id
        timeline.inferred_completion_method = "first_new_settler_unit_action_after_queue"


def _update_found_city_action(
    timeline: RunTimeline,
    actor_id: str,
    city_count: int,
    turn: int,
) -> None:
    if city_count == 2 and not timeline.city3_found_action_turn:
        timeline.city3_found_action_turn = turn
    if city_count >= 3 and not timeline.fourth_city_found_action_turn:
        timeline.fourth_city_found_action_turn = turn
        if not timeline.inferred_settler_complete_turn:
            timeline.inferred_settler_complete_turn = turn
            timeline.inferred_settler_actor_id = actor_id
            timeline.inferred_completion_method = "same_turn_fourth_city_found"


def _is_post_third_city_queue_action(
    timeline: RunTimeline,
    row: Mapping[str, Any],
    ctrl: str,
    name: str,
    turn: int,
    city_count: int,
    target_floor: int,
) -> bool:
    if ctrl != "city" or "produce settlers" not in name or not turn:
        return False
    if timeline.city3_settler_queue_turn:
        return False
    third_turn = timeline.third_city_turn or timeline.city3_found_action_turn
    if city_count >= 3 and (not target_floor or city_count < target_floor):
        return True
    return bool(third_turn and turn >= third_turn)


def _record_city3_settler_queue(
    timeline: RunTimeline,
    row: Mapping[str, Any],
    action: Mapping[str, Any],
    actor: Mapping[str, Any],
    turn: int,
) -> None:
    timeline.city3_settler_queue_turn = turn
    timeline.city3_queue_city_id = str(actor.get("city_id") or action.get("actor_id") or "")
    timeline.city3_size_at_queue = float_or_none(actor.get("size"))
    timeline.city3_food_surplus_at_queue = city_food_surplus(row, timeline.city3_queue_city_id)
    timeline.city3_growth_block_reason = str(
        actor.get("growth_block_reason") or row.get("growth_block_reason") or ""
    )


def _merge_stage_metrics(timeline: RunTimeline, row: Mapping[str, Any]) -> None:
    metrics = row.get("stage_metrics") if isinstance(row.get("stage_metrics"), Mapping) else {}
    timeline.max_city_count = max(timeline.max_city_count, safe_int(metrics.get("max_own_city_count")))
    if not timeline.third_city_turn:
        timeline.third_city_turn = safe_int(metrics.get("third_city_turn"))
    if not timeline.fourth_city_turn:
        timeline.fourth_city_turn = safe_int(metrics.get("fourth_city_turn"))


def _target_city_floor(row: Mapping[str, Any], actor: Mapping[str, Any]) -> int:
    target_floor = safe_int(actor.get("target_city_floor"))
    if target_floor:
        return target_floor
    frame = row.get("environment_frame") if isinstance(row.get("environment_frame"), Mapping) else {}
    facts = frame.get("facts") if isinstance(frame.get("facts"), Mapping) else {}
    return safe_int(facts.get("target_city_floor"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="traces/training/stage2_dataset.jsonl")
    parser.add_argument("--out", default="traces/diagnostics/stage2_settler_latency.json")
    args = parser.parse_args()
    report = analyze_stage2_settler_latency(args.dataset)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
