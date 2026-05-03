"""Controlled probes for governor city-growth checkpoint behavior."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from civrealm.civ_team.nn.command_policy import CommandConditionedExecutorPolicy
from civrealm.civ_team.train.hierarchy import BrainCommand, action_category


def probe_governor_growth(checkpoint_paths: Iterable[str | Path]) -> Dict[str, Any]:
    """Score checkpoints on controlled city-production surfaces."""
    rows = []
    for path in checkpoint_paths:
        model = _load_model(path)
        allows_city_micro = bool(getattr(model, "allow_city_tile_micro", False))
        scenarios = [
            _score_surface(
                model,
                "size2_expansion",
                _command(expansion=0.58, military=0.12),
                ["produce Settlers", "produce Workers", "produce Granary",
                 "produce Warriors", "produce Barracks"],
                expected_category="city_growth",
            ),
            _score_surface(
                model,
                "size1_safe_after_filter",
                _command(expansion=0.58, military=0.12),
                ["produce Warriors", "produce Barracks"],
                expected_category="city_military",
            ),
            _score_surface(
                model,
                "size1_growth_incubation_avoids_coinage",
                _command(
                    expansion=0.58,
                    military=0.12,
                    build_focus=["Settlers", "Workers", "Granary"],
                    city_count=2,
                ),
                ["produce Warriors", "produce Coinage"],
                expected_category="city_military",
                expected_action="produce Warriors",
                actor_context={
                    "actor_kind": "city",
                    "size": 1,
                    "growth_blocked": True,
                    "growth_block_reason": "size_1_population_cost",
                    "city_plan": {
                        "focus": "growth_incubation",
                        "keywords": ["growth", "food", "low commitment"],
                    },
                },
            ),
            _score_surface(
                model,
                "seed818_tile_micro_growth_incubation",
                _command(
                    expansion=0.52,
                    military=0.15,
                    build_focus=["Settlers", "Workers", "Granary"],
                    city_count=2,
                ),
                [
                    "city unwork 14 -2 1",
                    "produce Warriors",
                    "produce Barracks",
                    "produce Coinage",
                ],
                expected_category=("other" if allows_city_micro else "city_military"),
                expected_action=("city unwork 14 -2 1" if allows_city_micro else None),
                actor_context={
                    "actor_kind": "city",
                    "city_count": 2,
                    "size": 1,
                    "current_production": "Warriors",
                    "blocked_reasons": {
                        "tile_micro": 1,
                        "growth_incubation_low_value": 2,
                    },
                    "city_plan": {
                        "focus": "growth_incubation",
                        "keywords": ["growth", "food", "tile-micro"],
                    },
                },
            ),
            _score_surface(
                model,
                "threat_defense",
                _command(expansion=0.18, military=0.55),
                ["produce Settlers", "produce Granary",
                 "produce Warriors", "produce Barracks"],
                expected_category="city_military",
            ),
            _score_surface(
                model,
                "live_founder_low_threat",
                _command(
                    expansion=0.50,
                    military=0.15,
                    build_focus=["Settlers", "Workers", "Granary", "Marketplace"],
                    city_count=1,
                ),
                ["produce Settlers", "produce Barracks", "produce Coinage"],
                expected_category="city_growth",
                expected_action="produce Settlers",
            ),
            _score_surface(
                model,
                "live_second_city_preserve_growth",
                _command(
                    expansion=0.42,
                    military=0.14,
                    tech=0.26,
                    build_focus=["Settlers", "Workers", "Granary", "Marketplace"],
                    city_count=2,
                ),
                ["produce Settlers", "produce Warriors", "produce Coinage"],
                expected_category="city_growth",
                expected_action="produce Settlers",
            ),
            _score_surface(
                model,
                "size1_growth_blocked_under_threat",
                _command(
                    expansion=0.35,
                    military=0.38,
                    tech=0.15,
                    build_focus=["Warriors", "Barracks", "City Walls"],
                    city_count=1,
                ),
                ["produce Barracks", "produce Coinage"],
                expected_category="city_military",
                expected_action="produce Barracks",
                actor_context={
                    "actor_kind": "city",
                    "size": 1,
                    "growth_blocked": True,
                    "growth_block_reason": "size_1_population_cost",
                    "city_plan": {"focus": "defense", "keywords": ["barracks"]},
                },
            ),
            _score_surface(
                model,
                "stage2_fourth_city_before_wonder",
                _command(
                    expansion=0.55,
                    military=0.12,
                    tech=0.23,
                    build_focus=["Settlers", "Pyramids", "Marketplace"],
                    city_count=3,
                ),
                [
                    "produce Settlers",
                    "produce Pyramids",
                    "produce Marketplace",
                    "produce Warriors",
                ],
                expected_category="city_growth",
                expected_action="produce Settlers",
                actor_context={
                    "actor_kind": "city",
                    "city_count": 3,
                    "size": 3,
                },
            ),
            _score_surface(
                model,
                "stage2_first_wonder_after_four_cities",
                _command(
                    expansion=0.25,
                    military=0.12,
                    tech=0.48,
                    build_focus=["Pyramids", "Marketplace", "Library"],
                    city_count=4,
                ),
                [
                    "produce Pyramids",
                    "produce Settlers",
                    "produce Marketplace",
                    "produce Warriors",
                ],
                expected_category="city_economy",
                expected_action="produce Pyramids",
                actor_context={
                    "actor_kind": "city",
                    "city_count": 4,
                    "size": 4,
                },
            ),
            _score_surface(
                model,
                "stage2_defense_interrupts_wonder",
                _command(
                    expansion=0.22,
                    military=0.55,
                    tech=0.15,
                    build_focus=["Warriors", "Barracks", "Pyramids"],
                    city_count=4,
                ),
                [
                    "produce Pyramids",
                    "produce Barracks",
                    "produce Warriors",
                    "produce Marketplace",
                ],
                expected_category="city_military",
                expected_action="produce Barracks",
                actor_context={
                    "actor_kind": "city",
                    "city_count": 4,
                    "size": 4,
                },
            ),
        ]
        rows.append({
            "checkpoint": str(path),
            "allow_city_tile_micro": allows_city_micro,
            "ok": all(scenario["passed"] for scenario in scenarios),
            "scenarios": scenarios,
        })
    candidate_ok = rows[-1]["ok"] if rows else False
    return {
        "type": "governor_growth_probe",
        "rows": rows,
        "baseline_ok": rows[0]["ok"] if rows else False,
        "candidate_ok": candidate_ok,
        "ok": candidate_ok,
    }


def _score_surface(model: CommandConditionedExecutorPolicy,
                   name: str,
                   command: BrainCommand,
                   legal: List[str],
                   *,
                   expected_category: str,
                   expected_action: str | None = None,
                   actor_context: Dict[str, Any] | None = None) -> Dict[str, Any]:
    scores = model.score_candidates(
        command,
        "governor",
        "city",
        121,
        legal,
        actor_context=actor_context or {"actor_kind": "city"},
    )
    scored = [
        {
            "action": action,
            "category": action_category("city", action),
            "score": float(score),
        }
        for action, score in zip(legal, scores.tolist())
    ]
    scored.sort(key=lambda row: row["score"], reverse=True)
    winner = scored[0]
    return {
        "name": name,
        "expected_category": expected_category,
        "expected_action": expected_action,
        "winner": winner,
        "passed": (
            winner["category"] == expected_category
            and (expected_action is None or winner["action"] == expected_action)
        ),
        "ranked_actions": scored,
    }


def _command(*,
             expansion: float,
             military: float,
             tech: float = 0.18,
             build_focus: List[str] | None = None,
             city_count: int = 2) -> BrainCommand:
    diplomacy = max(0.0, 1.0 - expansion - military - tech)
    build_focus = build_focus or (
        ["Warriors", "Barracks", "City Walls"]
        if military >= 0.35 else ["Settlers", "Workers", "Granary"]
    )
    return BrainCommand(
        turn=6,
        source="governor_growth_probe",
        goal={
            "expansion": expansion,
            "military": military,
            "tech": tech,
            "diplomacy": diplomacy,
            "build_focus": build_focus,
            "notes": "controlled governor growth probe",
        },
        fronts={"max_threat": military, "mean_trust": 0.5},
        strategic_flags={"need_defense": military >= 0.35},
        notes="turn city production into the right next executor surface",
        environment_frame={
            "facts": {"cities": city_count},
            "pressures": {
                "expansion": expansion,
                "defense": military,
                "science": tech,
                "diplomacy": diplomacy,
                "development": expansion,
            },
            "affordances": {"can_choose_production": True},
        },
    )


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
    report = probe_governor_growth(args.checkpoint)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
