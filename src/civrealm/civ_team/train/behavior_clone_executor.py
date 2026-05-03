"""Behavior-clone tensor executors from heuristic/teacher traces.

This is the bridge from handwritten bootstrap behavior to learned "hands":
heuristics create legal-action demonstrations, then this trainer warm-starts a
command-conditioned executor policy before PPO or arena self-play.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from civrealm.civ_team.nn.command_policy import CommandConditionedExecutorPolicy
from civrealm.civ_team.train.arena_preference_prior import (
    ArenaPreferencePrior,
    build_arena_preference_prior,
)
from civrealm.civ_team.envs.quest_action_proxy import quest_action_proxy
from civrealm.civ_team.train.hierarchy import (
    action_category,
    command_from_record,
    executor_features_from_record,
    executor_feature_names,
    load_hierarchy_records,
)

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    F = None


@dataclass(frozen=True)
class BehaviorCloneConfig:
    epochs: int = 5
    lr: float = 1e-3
    hidden_dim: int = 96
    settlement_weight: float = 12.0
    city_growth_weight: float = 3.0
    city_economy_weight: float = 1.0
    checkpoint_path: Optional[str] = None
    init_checkpoint_path: Optional[str] = None
    validation_fraction: float = 0.0
    seed: int = 0
    objective_id: Optional[str] = None
    objective_relabel_margin: float = 0.20
    arena_prior_paths: tuple[str, ...] = ()
    arena_prior_weight: float = 0.50
    category_balance_target: int = 0
    feature_variant: str = "v1"
    allow_city_tile_micro: bool = False
    stage_weight: float = 3.0
    stage_focus_weight: float = 1.0


@dataclass(frozen=True)
class BehaviorCloneExample:
    role: str
    ctrl_type: str
    actor_id: Any
    legal_actions: List[str]
    target_index: int
    target_origin: str
    candidate_features: List[List[float]]
    record: Dict[str, Any]


def build_behavior_clone_examples(
    records: Iterable[Dict[str, Any]],
    teacher_sources: Sequence[str] = ("heuristic",),
    roles: Optional[Sequence[str]] = None,
    objective_id: Optional[str] = None,
    objective_relabel_margin: float = 0.20,
    arena_prior: Optional[ArenaPreferencePrior] = None,
    arena_prior_weight: float = 0.50,
    feature_variant: str = "v1",
    allow_city_micro_objective: bool = False,
) -> List[BehaviorCloneExample]:
    """Convert teacher action records into legal-action ranking examples."""
    sources = set(teacher_sources)
    role_filter = set(roles or [])
    examples: List[BehaviorCloneExample] = []
    for record in records:
        if record.get("type") != "action" or record.get("source") not in sources:
            continue
        role = str(record.get("role") or "unknown")
        if role_filter and role not in role_filter:
            continue
        action = record.get("action") or {}
        chosen = str(action.get("action_name") or "")
        legal = [str(a) for a in record.get("legal_actions") or []]
        if not chosen or chosen not in legal:
            continue
        command = command_from_record(record)
        ctrl_type = str(action.get("ctrl_type") or "unknown")
        target_index, target_origin = _select_target_index(
            legal,
            chosen,
            ctrl_type,
            role,
            record,
            objective_id=objective_id,
            objective_relabel_margin=objective_relabel_margin,
            arena_prior=arena_prior,
            arena_prior_weight=arena_prior_weight,
            allow_city_micro_objective=allow_city_micro_objective,
        )
        rows = []
        for candidate in legal:
            candidate_record = dict(record)
            candidate_record["action"] = dict(action)
            candidate_record["action"]["action_name"] = candidate
            rows.append(executor_features_from_record(
                candidate_record,
                command,
                action_category(ctrl_type, candidate),
                feature_variant=feature_variant,
            ))
        examples.append(BehaviorCloneExample(
            role=role,
            ctrl_type=ctrl_type,
            actor_id=action.get("actor_id"),
            legal_actions=legal,
            target_index=target_index,
            target_origin=target_origin,
            candidate_features=rows,
            record=dict(record),
        ))
    return examples


def train_behavior_clone_executor(
    trace_paths: Iterable[str | Path],
    cfg: Optional[BehaviorCloneConfig] = None,
    teacher_sources: Sequence[str] = ("heuristic",),
    roles: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Train a small command-conditioned policy from teacher traces."""
    cfg = cfg or BehaviorCloneConfig()
    records = load_hierarchy_records(trace_paths)
    arena_prior = (
        build_arena_preference_prior(cfg.arena_prior_paths)
        if cfg.arena_prior_paths else None
    )
    examples = build_behavior_clone_examples(
        records,
        teacher_sources,
        roles,
        objective_id=cfg.objective_id,
        objective_relabel_margin=cfg.objective_relabel_margin,
        arena_prior=arena_prior,
        arena_prior_weight=cfg.arena_prior_weight,
        feature_variant=cfg.feature_variant,
        allow_city_micro_objective=cfg.allow_city_tile_micro,
    )
    if not examples:
        return {"examples": 0, "epochs": 0, "role_counts": {}}
    if torch is None or F is None:
        raise RuntimeError("PyTorch is required for behavior cloning")

    model = CommandConditionedExecutorPolicy(
        input_dim=len(executor_feature_names(cfg.feature_variant)),
        hidden_dim=cfg.hidden_dim,
        feature_variant=cfg.feature_variant,
    )
    load_status = _load_initial_checkpoint(model, cfg.init_checkpoint_path)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    losses: List[float] = []
    train_examples, validation_examples = _split_examples(examples, cfg)
    optimizer_examples = _balance_training_examples(train_examples, cfg)
    for _epoch in range(max(1, int(cfg.epochs))):
        for ex in optimizer_examples:
            x = torch.tensor(ex.candidate_features, dtype=torch.float32)
            y = torch.tensor([ex.target_index], dtype=torch.long)
            logits = model.score_features(x).unsqueeze(0)
            loss = F.cross_entropy(logits, y) * _example_weight(ex, cfg)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))

    metrics = _rank_metrics(model, examples)
    validation_metrics = (
        _rank_metrics(model, validation_examples)
        if validation_examples else {}
    )
    if cfg.checkpoint_path:
        path = Path(cfg.checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "config": asdict(cfg),
            "executor_feature_names": list(executor_feature_names(cfg.feature_variant)),
            "executor_feature_variant": cfg.feature_variant,
            "allow_city_tile_micro": bool(cfg.allow_city_tile_micro),
            "teacher_sources": list(teacher_sources),
            "roles": list(roles or []),
            "objective_id": cfg.objective_id,
            "arena_prior_paths": list(cfg.arena_prior_paths),
            "arena_prior_weight": cfg.arena_prior_weight,
            "metrics": metrics,
            "validation_metrics": validation_metrics,
        }, path)
    return {
        "examples": len(examples),
        "train_examples": len(train_examples),
        "optimizer_examples": len(optimizer_examples),
        "validation_examples": len(validation_examples),
        "epochs": max(1, int(cfg.epochs)),
        "loss": sum(losses) / max(len(losses), 1),
        "checkpoint_loaded": load_status,
        "action_accuracy": metrics["action_accuracy"],
        "category_accuracy": metrics["category_accuracy"],
        "top3_action_accuracy": metrics["top3_action_accuracy"],
        "per_category_accuracy": metrics["per_category_accuracy"],
        "validation": validation_metrics,
        "objective_id": cfg.objective_id,
        "objective_relabel_margin": cfg.objective_relabel_margin,
        "arena_prior_paths": list(cfg.arena_prior_paths),
        "arena_prior_weight": cfg.arena_prior_weight,
        "arena_prior_roles": sorted((arena_prior.roles if arena_prior else {}).keys()),
        "target_origin_counts": _counts(ex.target_origin for ex in examples),
        "role_counts": _counts(ex.role for ex in examples),
        "ctrl_counts": _counts(ex.ctrl_type for ex in examples),
        "category_counts": _counts(_target_category(ex) for ex in examples),
        "train_category_counts": _counts(_target_category(ex) for ex in train_examples),
        "optimizer_category_counts": _counts(_target_category(ex) for ex in optimizer_examples),
        "stage_counts": _counts(_example_stage(ex) for ex in examples),
        "train_stage_counts": _counts(_example_stage(ex) for ex in train_examples),
        "optimizer_stage_counts": _counts(_example_stage(ex) for ex in optimizer_examples),
        "stage_focus_counts": _counts(_example_focus(ex) for ex in examples),
        "optimizer_stage_focus_counts": _counts(_example_focus(ex) for ex in optimizer_examples),
        "stage_weight": float(cfg.stage_weight),
        "stage_focus_weight": float(cfg.stage_focus_weight),
        "effective_example_weight_sum": sum(_example_weight(ex, cfg) for ex in optimizer_examples),
        "category_balance_target": int(cfg.category_balance_target),
        "feature_variant": cfg.feature_variant,
        "allow_city_tile_micro": bool(cfg.allow_city_tile_micro),
    }


def _rank_metrics(model: Any, examples: Sequence[BehaviorCloneExample]) -> Dict[str, Any]:
    if not examples:
        return {
            "action_accuracy": 0.0,
            "category_accuracy": 0.0,
            "top3_action_accuracy": 0.0,
            "per_category_accuracy": {},
        }
    action_correct = 0
    category_correct = 0
    top3_correct = 0
    per_category_total: Dict[str, int] = {}
    per_category_hit: Dict[str, int] = {}
    with torch.no_grad():
        for ex in examples:
            x = torch.tensor(ex.candidate_features, dtype=torch.float32)
            logits = model.score_features(x)
            pred = int(torch.argmax(logits).item())
            target_category = _target_category(ex)
            pred_category = action_category(ex.ctrl_type, ex.legal_actions[pred])
            action_correct += int(pred == ex.target_index)
            category_hit = pred_category == target_category
            category_correct += int(category_hit)
            k = min(3, len(ex.legal_actions))
            topk = torch.topk(logits, k=k).indices.tolist()
            top3_correct += int(ex.target_index in topk)
            per_category_total[target_category] = per_category_total.get(target_category, 0) + 1
            per_category_hit[target_category] = per_category_hit.get(target_category, 0) + int(category_hit)
    return {
        "action_accuracy": action_correct / len(examples),
        "category_accuracy": category_correct / len(examples),
        "top3_action_accuracy": top3_correct / len(examples),
        "per_category_accuracy": {
            key: per_category_hit.get(key, 0) / total
            for key, total in sorted(per_category_total.items())
        },
    }


def _split_examples(
    examples: Sequence[BehaviorCloneExample],
    cfg: BehaviorCloneConfig,
) -> tuple[List[BehaviorCloneExample], List[BehaviorCloneExample]]:
    frac = max(0.0, min(0.8, float(cfg.validation_fraction)))
    if frac <= 0.0 or len(examples) < 3:
        return list(examples), []
    shuffled = list(examples)
    random.Random(int(cfg.seed)).shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * frac)))
    return shuffled[n_val:], shuffled[:n_val]


def _balance_training_examples(
    examples: Sequence[BehaviorCloneExample],
    cfg: BehaviorCloneConfig,
) -> List[BehaviorCloneExample]:
    """Optionally resample categories so sparse skills are not drowned out."""
    target = int(cfg.category_balance_target)
    if target <= 0 or not examples:
        return list(examples)
    groups: Dict[str, List[BehaviorCloneExample]] = {}
    for ex in examples:
        groups.setdefault(_target_category(ex), []).append(ex)
    rng = random.Random(int(cfg.seed) + 10_009)
    balanced: List[BehaviorCloneExample] = []
    for category in sorted(groups):
        group = list(groups[category])
        if len(group) >= target:
            balanced.extend(rng.sample(group, target))
            continue
        balanced.extend(group)
        balanced.extend(rng.choice(group) for _ in range(target - len(group)))
    rng.shuffle(balanced)
    return balanced


def _load_initial_checkpoint(model: Any, path: Optional[str]) -> str:
    if not path:
        return "fresh"
    ckpt = Path(path)
    if not ckpt.exists():
        return "missing"
    try:
        try:
            data = torch.load(ckpt, map_location="cpu", weights_only=True)
        except TypeError:
            data = torch.load(ckpt, map_location="cpu")
        state = data.get("model", data) if isinstance(data, dict) else data
        try:
            model.load_state_dict(state)
        except RuntimeError:
            _load_compatible_state(model, state)
    except Exception as exc:
        return f"failed:{exc.__class__.__name__}"
    return "loaded"


def _load_compatible_state(model: Any, state: Mapping[str, Any]) -> None:
    current = model.state_dict()
    merged = {key: value.clone() for key, value in current.items()}
    for key, value in state.items():
        if key not in merged:
            continue
        if tuple(value.shape) == tuple(merged[key].shape):
            merged[key] = value
            continue
        if (
            key == "net.0.weight"
            and value.ndim == 2
            and merged[key].ndim == 2
            and value.shape[0] == merged[key].shape[0]
            and value.shape[1] <= merged[key].shape[1]
        ):
            merged[key][:, : value.shape[1]] = value
            if value.shape[1] < merged[key].shape[1]:
                merged[key][:, value.shape[1]:] = 0.0
    model.load_state_dict(merged)


def _select_target_index(legal: Sequence[str],
                         chosen: str,
                         ctrl_type: str,
                         role: str,
                         record: Dict[str, Any],
                         *,
                         objective_id: Optional[str],
                         objective_relabel_margin: float,
                         arena_prior: Optional[ArenaPreferencePrior],
                         arena_prior_weight: float,
                         allow_city_micro_objective: bool = False) -> tuple[int, str]:
    teacher_index = list(legal).index(chosen)
    if not objective_id and arena_prior is None:
        return teacher_index, "teacher"
    goal = record.get("goal") if isinstance(record.get("goal"), dict) else {}
    flags = (
        record.get("strategic_flags")
        if isinstance(record.get("strategic_flags"), dict)
        else {}
    )
    actor_context = record.get("actor_context") if isinstance(record.get("actor_context"), dict) else {}
    scores = []
    for candidate in legal:
        score = 0.0
        if _is_city_micro_action(candidate) and not allow_city_micro_objective:
            scores.append(-1.0)
            continue
        if objective_id:
            score += quest_action_proxy(
                objective_id,
                ctrl_type,
                candidate,
                goal=goal,
                strategic_flags=flags,
                actor_context=actor_context,
                legal_actions=legal,
            )
        if arena_prior is not None:
            score += float(arena_prior_weight) * arena_prior.action_score(
                role,
                ctrl_type,
                candidate,
                actor_context=actor_context,
            )
        scores.append(score)
    best_index = max(range(len(scores)), key=lambda idx: scores[idx])
    teacher_score = float(scores[teacher_index])
    best_score = float(scores[best_index])
    if best_index != teacher_index and best_score >= teacher_score + float(objective_relabel_margin):
        source = f"objective:{objective_id}" if objective_id else "arena_prior"
        if objective_id and arena_prior is not None:
            source = f"{source}+arena_prior"
        return int(best_index), source
    return teacher_index, "teacher"


def _is_city_micro_action(action_name: str) -> bool:
    text = str(action_name or "").lower().replace("_", " ")
    return (
        text.startswith("city work ")
        or text.startswith("city unwork ")
        or text.startswith("city change specialist ")
    )


def _example_weight(ex: BehaviorCloneExample, cfg: BehaviorCloneConfig) -> float:
    category = _target_category(ex)
    weight = 1.0
    if category == "settlement":
        weight = float(cfg.settlement_weight)
    elif category == "city_growth":
        weight = float(cfg.city_growth_weight)
    elif category == "city_economy":
        weight = float(cfg.city_economy_weight)
    if _example_stage(ex) == "2":
        weight *= max(0.0, float(cfg.stage_weight))
    if _example_focus(ex) not in {"", "generic", "unknown"}:
        weight *= max(0.0, float(cfg.stage_focus_weight))
    return weight


def _target_category(ex: BehaviorCloneExample) -> str:
    action = ex.legal_actions[ex.target_index]
    return action_category(ex.ctrl_type, action)


def _example_stage(ex: BehaviorCloneExample) -> str:
    stage = ex.record.get("stage")
    if stage is None:
        stage = ex.record.get("training_stage")
    if stage is None:
        return "unknown"
    text = str(stage).strip().lower()
    if text in {"stage2", "stage-2", "stage_2"}:
        return "2"
    return text or "unknown"


def _example_focus(ex: BehaviorCloneExample) -> str:
    focus = ex.record.get("stage_focus")
    if focus is None:
        return "unknown"
    text = str(focus).strip().lower()
    return text or "unknown"


def _counts(values: Iterable[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="append", default=[])
    ap.add_argument("--teacher-source", action="append", default=["heuristic"])
    ap.add_argument("--role", action="append", default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-dim", type=int, default=96)
    ap.add_argument("--settlement-weight", type=float, default=12.0)
    ap.add_argument("--city-growth-weight", type=float, default=3.0)
    ap.add_argument("--city-economy-weight", type=float, default=1.0)
    ap.add_argument(
        "--stage-weight",
        type=float,
        default=3.0,
        help="Multiplier for examples tagged with stage=2/stage2.",
    )
    ap.add_argument(
        "--stage-focus-weight",
        type=float,
        default=1.0,
        help=(
            "Additional multiplier for Stage-2 rows tagged with a non-generic "
            "stage_focus, e.g. fourth_city_production or "
            "post_fourth_wonder_or_compound."
        ),
    )
    ap.add_argument("--init-checkpoint", default=None)
    ap.add_argument("--validation-fraction", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--objective-id", default=None)
    ap.add_argument("--objective-relabel-margin", type=float, default=0.20)
    ap.add_argument("--arena-prior", action="append", default=[])
    ap.add_argument("--arena-prior-weight", type=float, default=0.50)
    ap.add_argument(
        "--category-balance-target",
        type=int,
        default=0,
        help=(
            "If >0, resample each target action category to this many optimizer "
            "examples per epoch. Evaluation metrics still use the original dataset."
        ),
    )
    ap.add_argument(
        "--feature-variant",
        default="v1",
        choices=[
            "v1",
            "route_v2",
            "actor_route_v2",
            "route_v3",
            "actor_route_v3",
            "route_v4",
            "actor_route_v4",
            "route_v5",
            "actor_route_v5",
            "route_v6",
            "actor_route_v6",
            "route_v7",
            "actor_route_v7",
        ],
        help="Feature encoder variant. Use newer route variants only for newly trained checkpoints.",
    )
    ap.add_argument("--allow-city-tile-micro", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--report-out", default=None)
    args = ap.parse_args()
    report = train_behavior_clone_executor(
        args.trace,
        BehaviorCloneConfig(
            epochs=args.epochs,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            settlement_weight=args.settlement_weight,
            city_growth_weight=args.city_growth_weight,
            city_economy_weight=args.city_economy_weight,
            stage_weight=args.stage_weight,
            stage_focus_weight=args.stage_focus_weight,
            checkpoint_path=args.out,
            init_checkpoint_path=args.init_checkpoint,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            objective_id=args.objective_id,
            objective_relabel_margin=args.objective_relabel_margin,
            arena_prior_paths=tuple(args.arena_prior or ()),
            arena_prior_weight=args.arena_prior_weight,
            category_balance_target=args.category_balance_target,
            feature_variant=args.feature_variant,
            allow_city_tile_micro=args.allow_city_tile_micro,
        ),
        teacher_sources=args.teacher_source,
        roles=args.role,
    )
    if args.report_out:
        path = Path(args.report_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
