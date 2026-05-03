"""Replay settler route decisions from live traces against BC checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from civrealm.civ_team.train.behavior_clone_executor import (
    build_behavior_clone_examples,
)
from civrealm.civ_team.train.hierarchy import action_category, load_hierarchy_records


def evaluate_settler_route(
    trace_path: str | Path,
    checkpoint_paths: Sequence[str | Path],
    *,
    actor_id: Any | None = None,
    teacher_sources: Sequence[str] = ("heuristic", "tensor_policy"),
) -> Dict[str, Any]:
    """Score checkpoints on settler route examples from a teacher/live trace."""
    records = _settler_route_records(load_hierarchy_records([trace_path]), actor_id=actor_id)
    rows = [_evaluate_checkpoint(path, records, teacher_sources) for path in checkpoint_paths]
    examples = build_behavior_clone_examples(records, teacher_sources=teacher_sources, roles=["engineer"])
    return {
        "type": "settler_route_replay_probe",
        "trace_path": str(trace_path),
        "actor_id": actor_id,
        "examples": len(examples),
        "teacher_actions": [
            {
                "turn": ex.record.get("turn"),
                "actor_id": ex.actor_id,
                "target": ex.legal_actions[ex.target_index],
                "target_category": action_category(ex.ctrl_type, ex.legal_actions[ex.target_index]),
                "build_city_legal": "build city" in ex.legal_actions,
            }
            for ex in examples
        ],
        "rows": rows,
        "ok": bool(rows) and all(row.get("ok") for row in rows),
    }


def _settler_route_records(records: Sequence[Mapping[str, Any]],
                           *,
                           actor_id: Any | None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for record in records:
        if record.get("type") != "action":
            continue
        action = record.get("action") if isinstance(record.get("action"), dict) else {}
        if str(action.get("ctrl_type") or "") != "unit":
            continue
        if actor_id is not None and str(action.get("actor_id")) != str(actor_id):
            continue
        actor_context = (
            record.get("actor_context")
            if isinstance(record.get("actor_context"), dict)
            else {}
        )
        unit_text = " ".join(
            str(actor_context.get(key) or "")
            for key in ("unit_name", "unit_type", "actor_kind")
        ).lower()
        action_name = str(action.get("action_name") or "")
        if "settler" not in unit_text and action_name != "build city":
            continue
        if action_category("unit", action_name) not in {"settlement", "exploration"}:
            continue
        legal = [str(item) for item in record.get("legal_actions") or []]
        if not legal or action_name not in legal:
            continue
        out.append(dict(record))
    return out


def _evaluate_checkpoint(path: str | Path,
                         records: Sequence[Mapping[str, Any]],
                         teacher_sources: Sequence[str]) -> Dict[str, Any]:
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
        if isinstance(data, dict):
            model.allow_city_tile_micro = bool(
                data.get("allow_city_tile_micro")
                or (data.get("config") or {}).get("allow_city_tile_micro")
            )
        state = data.get("model", data) if isinstance(data, dict) else data
        model.load_state_dict(state)
    except Exception as exc:
        return {"checkpoint": str(path), "ok": False, "error": repr(exc)}
    examples = build_behavior_clone_examples(
        records,
        teacher_sources=teacher_sources,
        roles=["engineer"],
        feature_variant=getattr(model, "feature_variant", "v1"),
    )
    decisions: List[Dict[str, Any]] = []
    hits = 0
    category_hits = 0
    with torch.no_grad():
        for ex in examples:
            x = torch.tensor(ex.candidate_features, dtype=torch.float32)
            logits = model.score_features(x)
            pred = int(torch.argmax(logits).item())
            target = ex.legal_actions[ex.target_index]
            winner = ex.legal_actions[pred]
            target_category = action_category(ex.ctrl_type, target)
            winner_category = action_category(ex.ctrl_type, winner)
            hit = winner == target
            category_hit = winner_category == target_category
            hits += int(hit)
            category_hits += int(category_hit)
            decisions.append({
                "turn": ex.record.get("turn"),
                "actor_id": ex.actor_id,
                "target": target,
                "winner": winner,
                "target_category": target_category,
                "winner_category": winner_category,
                "passed": hit,
                "category_passed": category_hit,
            })
    total = max(len(examples), 1)
    return {
        "checkpoint": str(path),
        "feature_variant": getattr(model, "feature_variant", "v1"),
        "examples": len(examples),
        "action_accuracy": hits / total,
        "category_accuracy": category_hits / total,
        "ok": bool(examples) and hits == len(examples),
        "decisions": decisions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--actor-id", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    report = evaluate_settler_route(
        args.trace,
        args.checkpoint,
        actor_id=args.actor_id,
    )
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
