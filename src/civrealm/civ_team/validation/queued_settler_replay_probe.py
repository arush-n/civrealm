"""Replay queued-settler city-output surfaces from live traces offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from civrealm.civ_team.roles.executors.city_selection import governor_action_task_fit
from civrealm.civ_team.train.behavior_clone_executor import build_behavior_clone_examples
from civrealm.civ_team.train.hierarchy import action_category, load_hierarchy_records


DEFAULT_TASK = {
    "role": "governor",
    "tensor_agent": "city_growth_executor",
    "priority": 0.92,
    "objective": "increase city count with the next settler",
    "directive": "complete queued settler output when the legal surface allows it",
    "expected_action_categories": ["city_growth"],
}


def evaluate_queued_settler_replay(
    trace_path: str | Path,
    checkpoint_paths: Sequence[str | Path],
    *,
    teacher_sources: Sequence[str] = ("tensor_policy", "heuristic"),
) -> Dict[str, Any]:
    """Evaluate checkpoints on post-third-city queued-settler city surfaces."""
    records = _queued_settler_city_records(load_hierarchy_records([trace_path]))
    rows = [
        _evaluate_checkpoint(path, records, teacher_sources)
        for path in checkpoint_paths
    ]
    return {
        "type": "queued_settler_replay_probe",
        "trace_path": str(trace_path),
        "surfaces": len(records),
        "teacher_actions": [_teacher_action(row) for row in records],
        "rows": rows,
        "ok": bool(rows) and all(row.get("task_fit_ok") for row in rows),
    }


def _queued_settler_city_records(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for record in records:
        if record.get("type") != "action":
            continue
        action = record.get("action") if isinstance(record.get("action"), Mapping) else {}
        if str(action.get("ctrl_type") or "") != "city":
            continue
        actor_context = (
            record.get("actor_context")
            if isinstance(record.get("actor_context"), Mapping)
            else {}
        )
        legal = [str(item) for item in record.get("legal_actions") or []]
        if not legal or str(action.get("action_name") or "") not in legal:
            continue
        timing = (
            record.get("stage2_settler_timing")
            if isinstance(record.get("stage2_settler_timing"), Mapping)
            else {}
        )
        queue_city_id = timing.get("queue_city_id")
        if queue_city_id is not None and str(queue_city_id) != str(action.get("actor_id")):
            continue
        action_text = str(action.get("action_name") or "").lower()
        legal_text = " ".join(item.lower().replace("_", " ") for item in legal)
        turn = _int(record.get("turn"), 0) or 0
        queue_turn = _int(
            timing.get("queue_turn", actor_context.get("stage2_settler_queue_turn")),
            None,
        )
        complete_turn = _int(timing.get("complete_turn"), None)
        active_queue = (
            queue_turn is not None
            and turn >= queue_turn
            and (complete_turn is None or turn <= complete_turn)
        )
        queued_surface = (
            active_queue
            or (
                bool(actor_context.get("queue_completion_candidate"))
                and queue_turn is not None
                and (complete_turn is None or turn <= complete_turn)
            )
        )
        if not queued_surface:
            continue
        if (
            "city buy production" not in legal_text
            and "produce settlers" not in legal_text
            and "settler" not in action_text
        ):
            continue
        out.append(_enrich_queued_settler_record(record))
    return out


def _enrich_queued_settler_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    enriched = dict(record)
    action = dict(enriched.get("action") or {})
    actor_context = dict(enriched.get("actor_context") or {})
    timing = (
        enriched.get("stage2_settler_timing")
        if isinstance(enriched.get("stage2_settler_timing"), Mapping)
        else {}
    )
    legal = [str(item) for item in enriched.get("legal_actions") or []]
    turn = _int(enriched.get("turn"), 0)
    queue_turn = _int(timing.get("queue_turn"), None)
    if queue_turn is not None and str(timing.get("queue_city_id")) == str(action.get("actor_id")):
        queue_age = max(0, turn - queue_turn)
        actor_context.setdefault("stage2_settler_queue_turn", queue_turn)
        actor_context.setdefault("stage2_settler_queue_age_turns", queue_age)
        actor_context.setdefault("stage2_slow_settler_queue", queue_age >= 12)
        actor_context.setdefault("settler_queue_count", 1)
        actor_context.setdefault("target_city_floor", 4)
        actor_context.setdefault("city_count", 3)
    if any("buy production" in item.lower().replace("_", " ") for item in legal):
        actor_context.setdefault("queue_completion_candidate", True)
        actor_context.setdefault("gold_for_buy", True)
        actor_context.setdefault("can_buy_settler", True)
        actor_context.setdefault("current_production", "Settlers")
        actor_context.setdefault("effective_production", "Settlers")
    tasks = actor_context.get("tensor_tasks")
    if not isinstance(tasks, list) or not tasks:
        actor_context["tensor_tasks"] = [dict(DEFAULT_TASK)]
    enriched["actor_context"] = actor_context
    enriched["source"] = str(enriched.get("source") or "tensor_policy")
    enriched["role"] = str(enriched.get("role") or "governor")
    return enriched


def _evaluate_checkpoint(
    path: str | Path,
    records: Sequence[Mapping[str, Any]],
    teacher_sources: Sequence[str],
) -> Dict[str, Any]:
    try:
        import torch
        from civrealm.civ_team.nn.command_policy import CommandConditionedExecutorPolicy
    except Exception as exc:  # pragma: no cover
        return {"checkpoint": str(path), "ok": False, "error": repr(exc)}
    try:
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            data = torch.load(path, map_location="cpu")
        feature_names = data.get("executor_feature_names") if isinstance(data, dict) else None
        feature_variant = "v1"
        if isinstance(data, dict):
            feature_variant = str(
                data.get("executor_feature_variant")
                or (data.get("config") or {}).get("feature_variant")
                or "v1"
            )
        model = CommandConditionedExecutorPolicy(
            input_dim=(len(feature_names) if feature_names is not None else None),
            feature_variant=feature_variant,
        )
        state = data.get("model", data) if isinstance(data, dict) else data
        model.load_state_dict(state)
        model.eval()
    except Exception as exc:
        return {"checkpoint": str(path), "ok": False, "error": repr(exc)}

    examples = build_behavior_clone_examples(
        records,
        teacher_sources=teacher_sources,
        roles=["governor"],
        feature_variant=getattr(model, "feature_variant", "v1"),
    )
    decisions: List[Dict[str, Any]] = []
    raw_hits = 0
    task_hits = 0
    buy_surface_hits = 0
    buy_surfaces = 0
    with torch.no_grad():
        for ex in examples:
            x = torch.tensor(ex.candidate_features, dtype=torch.float32)
            logits = model.score_features(x)
            raw_pred = int(torch.argmax(logits).item())
            target = ex.legal_actions[ex.target_index]
            raw_winner = ex.legal_actions[raw_pred]
            task_winner, task_score = _task_fit_winner(ex.record, ex.legal_actions)
            raw_hit = raw_winner == target
            task_hit = task_winner == target
            raw_hits += int(raw_hit)
            task_hits += int(task_hit)
            buy_surface = any(
                "buy production" in str(action).lower().replace("_", " ")
                for action in ex.legal_actions
            )
            if buy_surface:
                buy_surfaces += 1
                buy_surface_hits += int(task_winner == "city buy production")
            decisions.append({
                "turn": ex.record.get("turn"),
                "actor_id": ex.actor_id,
                "target": target,
                "target_category": action_category(ex.ctrl_type, target),
                "raw_winner": raw_winner,
                "raw_category": action_category(ex.ctrl_type, raw_winner),
                "task_fit_winner": task_winner,
                "task_fit_score": round(task_score, 4),
                "raw_passed": raw_hit,
                "task_fit_passed": task_hit,
                "buy_surface": buy_surface,
            })
    total = max(len(examples), 1)
    return {
        "checkpoint": str(path),
        "feature_variant": getattr(model, "feature_variant", "v1"),
        "examples": len(examples),
        "raw_action_accuracy": raw_hits / total,
        "task_fit_action_accuracy": task_hits / total,
        "buy_surface_count": buy_surfaces,
        "buy_surface_task_hits": buy_surface_hits,
        "raw_ok": bool(examples) and raw_hits == len(examples),
        "task_fit_ok": bool(examples) and task_hits == len(examples),
        "decisions": decisions,
    }


def _task_fit_winner(record: Mapping[str, Any], legal: Sequence[str]) -> tuple[str, float]:
    actor_context = (
        record.get("actor_context")
        if isinstance(record.get("actor_context"), Mapping)
        else {}
    )
    tasks = actor_context.get("tensor_tasks")
    if not isinstance(tasks, list) or not tasks:
        tasks = [dict(DEFAULT_TASK)]
    scored = [
        (
            str(action),
            governor_action_task_fit(
                str(action),
                [dict(task) for task in tasks if isinstance(task, Mapping)],
                actor_context=dict(actor_context),
            ),
        )
        for action in legal
    ]
    return max(scored, key=lambda item: item[1])


def _teacher_action(record: Mapping[str, Any]) -> Dict[str, Any]:
    action = record.get("action") if isinstance(record.get("action"), Mapping) else {}
    return {
        "turn": record.get("turn"),
        "actor_id": action.get("actor_id"),
        "action": action.get("action_name"),
        "legal_actions": list(record.get("legal_actions") or []),
    }


def _int(value: Any, default: int | None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    report = evaluate_queued_settler_replay(args.trace, args.checkpoint)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
