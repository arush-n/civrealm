"""Controlled probes for engineer fourth-city settlement checkpoint behavior."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from civrealm.civ_team.nn.command_policy import CommandConditionedExecutorPolicy
from civrealm.civ_team.train.hierarchy import BrainCommand, action_category


def probe_engineer_settlement(checkpoint_paths: Iterable[str | Path]) -> Dict[str, Any]:
    """Score checkpoints on controlled settler/worker unit surfaces."""
    rows = []
    for path in checkpoint_paths:
        model = _load_model(path)
        scenarios = [
            _score_surface(
                model,
                "third_city_found_now",
                _command(city_count=2, directives=["settle_third_city"]),
                ["build city", "move North", "plant", "fortify"],
                expected_category="settlement",
                expected_action="build city",
                actor_context=_unit("Settlers", city_count=2),
            ),
            _score_surface(
                model,
                "fourth_city_found_now",
                _command(city_count=3, directives=["settle_fourth_city"]),
                ["build city", "move North", "plant", "fortify"],
                expected_category="settlement",
                expected_action="build city",
                actor_context=_unit("Settlers", city_count=3),
            ),
            _score_surface(
                model,
                "fourth_settler_moves_to_site",
                _command(city_count=3, directives=["settle_fourth_city"]),
                ["move NorthWest", "move South", "plant", "fortify"],
                expected_category="exploration",
                expected_action="move NorthWest",
                actor_context=_unit("Settlers", city_count=3),
            ),
            _score_surface(
                model,
                "settler_avoids_worker_job",
                _command(
                    city_count=3,
                    directives=["settle_fourth_city", "avoid_worker_jobs_for_settlers"],
                ),
                ["move East", "build road", "plant", "fortify"],
                expected_category="exploration",
                expected_action="move East",
                actor_context=_unit("Settlers", city_count=3),
            ),
            _score_surface(
                model,
                "worker_connects_after_four_cities",
                _command(
                    city_count=4,
                    expansion=0.32,
                    directives=["connect_cities"],
                ),
                ["build road", "irrigation", "move North", "plant"],
                expected_category="infrastructure",
                expected_action="build road",
                actor_context=_unit("Workers", city_count=4),
            ),
        ]
        rows.append({
            "checkpoint": str(path),
            "ok": all(row["passed"] for row in scenarios),
            "scenarios": scenarios,
        })
    return {
        "type": "engineer_settlement_probe",
        "rows": rows,
        "baseline_ok": rows[0]["ok"] if rows else False,
        "candidate_ok": rows[-1]["ok"] if rows else False,
        "ok": all(bool(row.get("ok")) for row in rows),
    }


def _score_surface(model: CommandConditionedExecutorPolicy,
                   name: str,
                   command: BrainCommand,
                   legal: List[str],
                   *,
                   expected_category: str,
                   expected_action: str,
                   actor_context: Dict[str, Any]) -> Dict[str, Any]:
    scores = model.score_candidates(
        command,
        "engineer",
        "unit",
        301,
        legal,
        actor_context=actor_context,
    )
    ranked = [
        {
            "action": action,
            "category": action_category("unit", action),
            "score": float(score),
        }
        for action, score in zip(legal, scores.tolist())
    ]
    ranked.sort(key=lambda row: row["score"], reverse=True)
    winner = ranked[0]
    return {
        "name": name,
        "expected_category": expected_category,
        "expected_action": expected_action,
        "winner": winner,
        "passed": (
            winner["category"] == expected_category
            and winner["action"] == expected_action
        ),
        "ranked_actions": ranked,
    }


def _command(*,
             city_count: int,
             directives: List[str],
             expansion: float = 0.64,
             military: float = 0.12) -> BrainCommand:
    tech = 0.14
    diplomacy = max(0.0, 1.0 - expansion - military - tech)
    return BrainCommand(
        turn=18,
        source="engineer_settlement_probe",
        goal={
            "expansion": expansion,
            "military": military,
            "tech": tech,
            "diplomacy": diplomacy,
            "build_focus": ["Settlers", "Workers", "Granary"],
            "notes": "controlled engineer settlement probe",
        },
        fronts={"max_threat": military, "mean_trust": 0.5},
        strategic_flags={"need_defense": military >= 0.35},
        notes="turn settlement directives into legal unit actions",
        environment_frame={
            "facts": {"cities": city_count},
            "pressures": {"expansion": expansion, "defense": military},
            "affordances": {"can_found_city": True, "can_improve_land": True},
            "tensor_directives": {"engineer": directives},
        },
    )


def _unit(unit_type: str, *, city_count: int) -> Dict[str, Any]:
    return {
        "actor_kind": "unit",
        "unit_name": unit_type,
        "unit_type": unit_type,
        "city_count": city_count,
    }


def _load_model(path: str | Path) -> CommandConditionedExecutorPolicy:
    import torch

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
    model.load_state_dict(data.get("model", data) if isinstance(data, dict) else data)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    report = probe_engineer_settlement(args.checkpoint)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
