"""Data model and scoring rules for Stage-2 settler latency diagnostics."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional


@dataclass
class RunTimeline:
    report: str
    trace: str = ""
    rows: int = 0
    max_city_count: int = 0
    third_city_turn: int = 0
    fourth_city_turn: int = 0
    city3_found_action_turn: int = 0
    city3_settler_queue_turn: int = 0
    city3_queue_city_id: str = ""
    city3_size_at_queue: Optional[float] = None
    city3_food_surplus_at_queue: Optional[float] = None
    city3_growth_block_reason: str = ""
    inferred_settler_complete_turn: int = 0
    inferred_settler_actor_id: str = ""
    inferred_completion_method: str = ""
    fourth_city_found_action_turn: int = 0
    queue_to_complete_turns: Optional[int] = None
    queue_to_fourth_city_turns: Optional[int] = None
    complete_to_fourth_city_turns: Optional[int] = None
    pre_queue_settler_actor_ids: set[str] = field(default_factory=set)
    diagnosis: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "report": self.report,
            "trace": self.trace,
            "rows": self.rows,
            "max_city_count": self.max_city_count,
            "third_city_turn": self.third_city_turn,
            "fourth_city_turn": self.fourth_city_turn,
            "city3_found_action_turn": self.city3_found_action_turn,
            "city3_settler_queue_turn": self.city3_settler_queue_turn,
            "city3_queue_city_id": self.city3_queue_city_id,
            "city3_size_at_queue": self.city3_size_at_queue,
            "city3_food_surplus_at_queue": self.city3_food_surplus_at_queue,
            "city3_growth_block_reason": self.city3_growth_block_reason,
            "inferred_settler_complete_turn": self.inferred_settler_complete_turn,
            "inferred_settler_actor_id": self.inferred_settler_actor_id,
            "inferred_completion_method": self.inferred_completion_method,
            "fourth_city_found_action_turn": self.fourth_city_found_action_turn,
            "queue_to_complete_turns": self.queue_to_complete_turns,
            "queue_to_fourth_city_turns": self.queue_to_fourth_city_turns,
            "complete_to_fourth_city_turns": self.complete_to_fourth_city_turns,
            "diagnosis": self.diagnosis,
        }


def finalize_timeline(timeline: RunTimeline) -> None:
    if timeline.city3_settler_queue_turn and timeline.inferred_settler_complete_turn:
        timeline.queue_to_complete_turns = (
            timeline.inferred_settler_complete_turn - timeline.city3_settler_queue_turn
        )
    fourth = timeline.fourth_city_turn or timeline.fourth_city_found_action_turn
    if timeline.city3_settler_queue_turn and fourth:
        timeline.queue_to_fourth_city_turns = fourth - timeline.city3_settler_queue_turn
    if timeline.inferred_settler_complete_turn and fourth:
        timeline.complete_to_fourth_city_turns = fourth - timeline.inferred_settler_complete_turn
    timeline.diagnosis = diagnose_timeline(timeline)


def diagnose_timeline(timeline: RunTimeline) -> str:
    if not timeline.city3_settler_queue_turn:
        return "no_post_third_settler_queue_seen"
    if timeline.queue_to_complete_turns is None:
        if timeline.city3_size_at_queue is not None and timeline.city3_size_at_queue < 2:
            return "settler_queued_in_size_one_city_no_completion_seen"
        return "settler_completion_not_observed"
    if timeline.queue_to_complete_turns > 12:
        return "queue_to_complete_gt_12_turns_production_or_growth_latency"
    if timeline.queue_to_fourth_city_turns is None:
        return "settler_completed_but_fourth_city_not_observed"
    if (
        timeline.complete_to_fourth_city_turns is not None
        and timeline.complete_to_fourth_city_turns > 6
    ):
        return "settler_completed_but_route_or_founding_lagged"
    return "pipeline_latency_within_expected_range"


def summarize_timelines(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = list(rows)
    complete_gaps = [
        int(row["queue_to_complete_turns"])
        for row in rows
        if row.get("queue_to_complete_turns") is not None
    ]
    fourth_gaps = [
        int(row["queue_to_fourth_city_turns"])
        for row in rows
        if row.get("queue_to_fourth_city_turns") is not None
    ]
    diagnoses: Dict[str, int] = {}
    for row in rows:
        diagnosis = str(row.get("diagnosis") or "")
        diagnoses[diagnosis] = diagnoses.get(diagnosis, 0) + 1
    return {
        "runs_with_queue": sum(1 for row in rows if row.get("city3_settler_queue_turn")),
        "runs_with_inferred_completion": len(complete_gaps),
        "runs_with_fourth_city": sum(
            1
            for row in rows
            if row.get("fourth_city_turn") or row.get("fourth_city_found_action_turn")
        ),
        "mean_queue_to_complete_turns": _mean(complete_gaps),
        "max_queue_to_complete_turns": max(complete_gaps, default=None),
        "mean_queue_to_fourth_city_turns": _mean(fourth_gaps),
        "max_queue_to_fourth_city_turns": max(fourth_gaps, default=None),
        "diagnoses": diagnoses,
    }


def _mean(values: Iterable[int]) -> Optional[float]:
    values = list(values)
    if not values:
        return None
    return round(sum(values) / len(values), 4)
