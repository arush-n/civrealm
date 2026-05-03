"""Focused governor city-production timing traces for BC training.

These records are synthetic but env-shaped: they encode legal Freeciv city
action surfaces where the correct tensor behavior depends on strategic context.
They are training examples only; runtime action selection remains model-based.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from pydantic import BaseModel, Field


class CityTimingSurface(BaseModel):
    name: str
    turn: int
    city_id: int = 121
    city_size: int
    current_production: str = ""
    city_count: int
    unit_count: int = 4
    expansion: float
    military: float
    tech: float
    diplomacy: float
    max_threat: float = 0.0
    need_defense: bool = False
    growth_blocked: bool = False
    growth_block_reason: str = ""
    blocked_reasons: Dict[str, int] = Field(default_factory=dict)
    city_plan_focus: str = ""
    city_plan_keywords: List[str] = Field(default_factory=list)
    legal_actions: List[str]
    target_action: str
    build_focus: List[str] = Field(default_factory=list)
    tensor_directives: List[str] = Field(default_factory=list)
    target_city_floor: int = 4


def default_city_timing_surfaces() -> List[CityTimingSurface]:
    """Return curated city surfaces from the observed early-game bottleneck."""
    return [
        CityTimingSurface(
            name="founding_safe_settler_queue",
            turn=1,
            city_size=2,
            city_count=1,
            expansion=0.50,
            military=0.15,
            tech=0.19,
            diplomacy=0.16,
            legal_actions=["produce Settlers", "produce Barracks", "produce Coinage"],
            target_action="produce Settlers",
            build_focus=["Settlers", "Workers", "Granary"],
            tensor_directives=["prefer_settlers", "prefer_workers", "avoid_coinage"],
        ),
        CityTimingSurface(
            name="second_city_safe_keep_expanding",
            turn=5,
            city_size=2,
            city_count=2,
            expansion=0.42,
            military=0.14,
            tech=0.26,
            diplomacy=0.18,
            legal_actions=["produce Settlers", "produce Warriors", "produce Coinage"],
            target_action="produce Settlers",
            build_focus=["Settlers", "Workers", "Granary"],
            tensor_directives=["preserve_growth", "avoid_coinage"],
        ),
        CityTimingSurface(
            name="moderate_threat_keep_third_city_timing",
            turn=12,
            city_size=2,
            city_count=2,
            expansion=0.58,
            military=0.28,
            tech=0.08,
            diplomacy=0.06,
            max_threat=0.38,
            need_defense=True,
            legal_actions=["produce Settlers", "produce Warriors", "produce Barracks"],
            target_action="produce Settlers",
            build_focus=["Settlers", "Workers", "Warriors"],
            city_plan_focus="balanced_expansion",
            city_plan_keywords=["settlers", "screening-warriors"],
            tensor_directives=["keep_expansion_tempo", "do_not_overreact_to_moderate_threat"],
        ),
        CityTimingSurface(
            name="growth_infra_when_no_settler_surface",
            turn=8,
            city_size=2,
            city_count=2,
            expansion=0.45,
            military=0.12,
            tech=0.25,
            diplomacy=0.18,
            legal_actions=["produce Granary", "produce Barracks", "produce Coinage"],
            target_action="produce Granary",
            build_focus=["Granary", "Settlers", "Workers"],
            tensor_directives=["preserve_growth", "avoid_coinage"],
        ),
        CityTimingSurface(
            name="small_city_after_safety_filter",
            turn=3,
            city_size=1,
            city_count=2,
            expansion=0.48,
            military=0.16,
            tech=0.20,
            diplomacy=0.16,
            legal_actions=["produce Warriors", "produce Coinage"],
            target_action="produce Warriors",
            build_focus=["Settlers", "Workers", "Granary"],
            growth_blocked=True,
            growth_block_reason="size_1_population_cost",
            city_plan_focus="growth_incubation",
            city_plan_keywords=["growth", "food", "low commitment"],
            tensor_directives=["prefer_settlers", "prefer_workers", "avoid_coinage"],
        ),
        CityTimingSurface(
            name="seed818_tile_micro_blocked_choose_safe_unit",
            turn=7,
            city_size=1,
            current_production="Warriors",
            city_count=2,
            expansion=0.50,
            military=0.16,
            tech=0.18,
            diplomacy=0.16,
            legal_actions=[
                "city unwork 14 -2 1",
                "produce Warriors",
                "produce Barracks",
                "produce Coinage",
            ],
            target_action="produce Warriors",
            build_focus=["Settlers", "Workers", "Granary"],
            growth_blocked=True,
            growth_block_reason="size_1_population_cost",
            blocked_reasons={"tile_micro": 1, "population_risk": 1},
            city_plan_focus="growth_incubation",
            city_plan_keywords=["growth", "avoid-tile-micro", "low-commitment"],
            tensor_directives=[
                "growth_incubation",
                "low_commitment",
                "avoid_tile_micro",
                "avoid_coinage",
            ],
        ),
        CityTimingSurface(
            name="seed818_size1_keep_settler_queue_after_city2",
            turn=7,
            city_size=1,
            current_production="Settlers",
            city_count=2,
            expansion=0.54,
            military=0.15,
            tech=0.18,
            diplomacy=0.13,
            legal_actions=[
                "produce Settlers",
                "produce Warriors",
                "produce Barracks",
                "produce Coinage",
            ],
            target_action="produce Settlers",
            build_focus=["Settlers", "Workers", "Granary"],
            growth_blocked=True,
            growth_block_reason="size_1_population_cost",
            blocked_reasons={"population_risk": 1},
            city_plan_focus="growth_incubation",
            city_plan_keywords=["settlers", "city-three", "do-not-flip-defense"],
            tensor_directives=[
                "recover_third_city_timing",
                "keep_settler_queue_until_city3",
                "do_not_flip_to_warriors_without_real_threat",
                "avoid_coinage",
            ],
        ),
        CityTimingSurface(
            name="seed818_size1_defense_exception",
            turn=7,
            city_size=1,
            current_production="Settlers",
            city_count=2,
            expansion=0.32,
            military=0.55,
            tech=0.08,
            diplomacy=0.05,
            max_threat=0.62,
            need_defense=True,
            legal_actions=[
                "produce Settlers",
                "produce Warriors",
                "produce Barracks",
                "produce Coinage",
            ],
            target_action="produce Barracks",
            build_focus=["Warriors", "Barracks", "City Walls"],
            growth_blocked=True,
            growth_block_reason="size_1_population_cost",
            blocked_reasons={"population_risk": 1},
            city_plan_focus="defense",
            city_plan_keywords=["threat", "barracks", "interrupt-settler"],
            tensor_directives=[
                "prefer_barracks_or_walls",
                "defense_interrupts_settler_queue",
            ],
        ),
        CityTimingSurface(
            name="size1_growth_blocked_under_threat",
            turn=4,
            city_size=1,
            current_production="Warriors",
            city_count=1,
            expansion=0.35,
            military=0.38,
            tech=0.15,
            diplomacy=0.12,
            max_threat=0.55,
            need_defense=True,
            legal_actions=["produce Barracks", "produce Coinage"],
            target_action="produce Barracks",
            build_focus=["Warriors", "Barracks", "City Walls"],
            growth_blocked=True,
            growth_block_reason="size_1_population_cost",
            city_plan_focus="defense",
            city_plan_keywords=["barracks"],
            tensor_directives=["prefer_barracks_or_walls", "defend_size_one_city"],
        ),
        CityTimingSurface(
            name="visible_threat_defense",
            turn=6,
            city_size=2,
            city_count=2,
            expansion=0.25,
            military=0.55,
            tech=0.12,
            diplomacy=0.08,
            max_threat=0.62,
            need_defense=True,
            legal_actions=["produce Settlers", "produce Barracks", "produce Warriors"],
            target_action="produce Barracks",
            build_focus=["Warriors", "Barracks", "City Walls"],
            tensor_directives=["prefer_defenders", "prefer_barracks_or_walls"],
        ),
        CityTimingSurface(
            name="post_expansion_compound_science",
            turn=18,
            city_size=3,
            city_count=3,
            expansion=0.25,
            military=0.18,
            tech=0.42,
            diplomacy=0.15,
            legal_actions=["produce Library", "produce Marketplace", "produce Warriors"],
            target_action="produce Library",
            build_focus=["Library", "Marketplace"],
            tensor_directives=["compound_research", "avoid_coinage"],
        ),
    ]


def stage2_city_timing_surfaces() -> List[CityTimingSurface]:
    """Return post-third-city surfaces for fourth-city and first-wonder timing."""
    return [
        CityTimingSurface(
            name="late_third_city_recover_settler_queue",
            turn=14,
            city_size=2,
            current_production="Settlers",
            city_count=2,
            expansion=0.62,
            military=0.18,
            tech=0.12,
            diplomacy=0.08,
            max_threat=0.22,
            legal_actions=[
                "produce Settlers",
                "produce Warriors",
                "produce Barracks",
                "produce Coinage",
            ],
            target_action="produce Settlers",
            build_focus=["Settlers", "Workers", "Granary"],
            city_plan_focus="recover_third_city_timing",
            city_plan_keywords=["settlers", "city-three", "do-not-flip-defense"],
            tensor_directives=[
                "recover_third_city_timing",
                "keep_settler_queue_until_city3",
                "do_not_flip_to_warriors_without_real_threat",
                "avoid_coinage",
            ],
        ),
        CityTimingSurface(
            name="low_threat_keep_fourth_city_queue",
            turn=18,
            city_size=2,
            current_production="Settlers",
            city_count=3,
            expansion=0.62,
            military=0.16,
            tech=0.14,
            diplomacy=0.08,
            max_threat=0.20,
            legal_actions=[
                "produce Settlers",
                "produce Warriors",
                "produce Barracks",
                "produce Coinage",
            ],
            target_action="produce Settlers",
            build_focus=["Settlers", "Workers", "Marketplace"],
            city_plan_focus="fourth_city_timing",
            city_plan_keywords=["settlers", "city-four", "delay-wonder"],
            tensor_directives=[
                "queue_fourth_settler_before_wonder",
                "fourth_city_before_compounding",
                "do_not_flip_to_warriors_without_real_threat",
                "avoid_coinage",
            ],
        ),
        CityTimingSurface(
            name="third_city_safe_queue_fourth_settler",
            turn=22,
            city_size=3,
            city_count=3,
            expansion=0.55,
            military=0.12,
            tech=0.23,
            diplomacy=0.10,
            legal_actions=[
                "produce Settlers",
                "produce Pyramids",
                "produce Marketplace",
                "produce Warriors",
            ],
            target_action="produce Settlers",
            build_focus=["Settlers", "Pyramids", "Marketplace"],
            city_plan_focus="fourth_city_timing",
            city_plan_keywords=["settlers", "frontier", "delay-wonder"],
            tensor_directives=[
                "fourth_city_before_wonder",
                "prefer_settlers",
                "avoid_premature_wonder",
            ],
        ),
        CityTimingSurface(
            name="four_cities_start_first_wonder",
            turn=34,
            city_size=4,
            city_count=4,
            expansion=0.25,
            military=0.12,
            tech=0.48,
            diplomacy=0.15,
            legal_actions=[
                "produce Pyramids",
                "produce Settlers",
                "produce Marketplace",
                "produce Warriors",
            ],
            target_action="produce Pyramids",
            build_focus=["Pyramids", "Marketplace", "Library"],
            city_plan_focus="first_wonder",
            city_plan_keywords=["wonder", "compound", "stable-four-cities"],
            tensor_directives=[
                "start_wonder_after_expansion_floor",
                "compound_research",
                "avoid_coinage",
            ],
            target_city_floor=4,
        ),
        CityTimingSurface(
            name="post_fourth_keep_fifth_city_settler_queue",
            turn=34,
            city_size=3,
            current_production="Settlers",
            city_count=4,
            expansion=0.50,
            military=0.14,
            tech=0.20,
            diplomacy=0.16,
            legal_actions=[
                "produce Settlers",
                "produce Granary",
                "produce Marketplace",
                "produce Warriors",
            ],
            target_action="produce Settlers",
            build_focus=["Settlers", "Granary", "Marketplace"],
            city_plan_focus="fifth_city_timing",
            city_plan_keywords=["settlers", "city-five", "delay-compounding"],
            tensor_directives=[
                "queue_fifth_settler_before_compounding",
                "prefer_settlers",
                "avoid_premature_granary",
            ],
            target_city_floor=5,
        ),
        CityTimingSurface(
            name="post_fourth_new_city_delay_granary_until_fifth_city",
            turn=37,
            city_size=2,
            current_production="Granary",
            city_count=4,
            expansion=0.49,
            military=0.16,
            tech=0.19,
            diplomacy=0.16,
            legal_actions=[
                "produce Settlers",
                "produce Granary",
                "produce Barracks",
                "produce Coinage",
            ],
            target_action="produce Settlers",
            build_focus=["Settlers", "Granary", "Marketplace"],
            city_plan_focus="fifth_city_timing",
            city_plan_keywords=["settlers", "city-five", "do-not-settle-for-granary"],
            tensor_directives=[
                "queue_fifth_settler_before_compounding",
                "prefer_settlers",
                "avoid_coinage",
            ],
            target_city_floor=5,
        ),
        CityTimingSurface(
            name="threat_delays_first_wonder_for_defense",
            turn=32,
            city_size=4,
            city_count=4,
            expansion=0.22,
            military=0.55,
            tech=0.15,
            diplomacy=0.08,
            max_threat=0.62,
            need_defense=True,
            legal_actions=[
                "produce Pyramids",
                "produce Barracks",
                "produce Warriors",
                "produce Marketplace",
            ],
            target_action="produce Barracks",
            build_focus=["Warriors", "Barracks", "Pyramids"],
            city_plan_focus="defense_before_wonder",
            city_plan_keywords=["threat", "barracks", "delay-wonder"],
            tensor_directives=[
                "prefer_barracks_or_walls",
                "defense_interrupts_wonder",
            ],
        ),
        CityTimingSurface(
            name="four_cities_compound_marketplace_if_no_wonder_surface",
            turn=36,
            city_size=4,
            city_count=4,
            expansion=0.20,
            military=0.10,
            tech=0.45,
            diplomacy=0.25,
            legal_actions=[
                "produce Marketplace",
                "produce Settlers",
                "produce Warriors",
                "produce Coinage",
            ],
            target_action="produce Marketplace",
            build_focus=["Marketplace", "Library", "Pyramids"],
            city_plan_focus="post_expansion_compounding",
            city_plan_keywords=["marketplace", "science", "gold"],
            tensor_directives=["compound_research", "avoid_coinage"],
        ),
    ]


def surface_to_record(surface: CityTimingSurface, *, source: str = "city_timing_teacher") -> Dict[str, Any]:
    """Convert a timing surface into an action-record trace row."""
    record = {
        "type": "action",
        "turn": surface.turn,
        "role": "governor",
        "source": source,
        "score": 1.0,
        "urgency": 0.2,
        "proposal_count": len(surface.legal_actions),
        "goal": {
            "expansion": surface.expansion,
            "military": surface.military,
            "tech": surface.tech,
            "diplomacy": surface.diplomacy,
            "build_focus": list(surface.build_focus),
            "notes": f"city timing surface: {surface.name}",
        },
        "fronts": {"max_threat": surface.max_threat, "mean_trust": 0.5},
        "strategic_flags": {
            "need_defense": surface.need_defense,
            "need_diplomacy": False,
        },
        "environment_frame": {
            "phase": "founding" if surface.turn < 12 else "development",
            "facts": {
                "cities": surface.city_count,
                "units": surface.unit_count,
                "target_city_floor": surface.target_city_floor,
            },
            "pressures": {
                "expansion": surface.expansion,
                "defense": surface.max_threat,
                "science": surface.tech,
                "diplomacy": surface.diplomacy,
                "development": max(surface.expansion, surface.tech),
            },
            "affordances": {"can_choose_production": True},
            "tensor_directives": {"governor": list(surface.tensor_directives)},
        },
        "actor_context": {
            "actor_kind": "city",
            "city_id": surface.city_id,
            "city_count": surface.city_count,
            "target_city_floor": surface.target_city_floor,
            "size": surface.city_size,
            "population": surface.city_size,
            "current_production": surface.current_production,
            "city_maturity": "mature" if surface.city_size >= 2 else "fragile",
            "city_health": "healthy",
            "growth_blocked": surface.growth_blocked,
            "growth_block_reason": surface.growth_block_reason,
            "blocked_reasons": dict(surface.blocked_reasons),
            "city_plan": {
                "focus": surface.city_plan_focus,
                "keywords": list(surface.city_plan_keywords),
            } if surface.city_plan_focus else {},
        },
        "city_action_safety": {
            "city_size": surface.city_size,
            "current_production": surface.current_production,
            "blocked_reasons": dict(surface.blocked_reasons)
            or ({"population_risk": 1} if surface.growth_blocked else {}),
            "growth_blocked": surface.growth_blocked,
            "growth_block_reason": surface.growth_block_reason or None,
            "raw_legal_count": len(surface.legal_actions) + (1 if surface.growth_blocked else 0),
            "candidate_legal_count": len(surface.legal_actions),
        },
        "candidate_legal_actions": list(surface.legal_actions),
        "growth_block_reason": surface.growth_block_reason or None,
        "action": {
            "ctrl_type": "city",
            "actor_id": surface.city_id,
            "action_name": surface.target_action,
        },
        "legal_actions": list(surface.legal_actions),
    }
    if str(source).startswith("stage2"):
        record["stage"] = "2"
        record["training_stage"] = "stage2"
    return record


def write_city_timing_trace(path: str | Path,
                            surfaces: Iterable[CityTimingSurface] | None = None,
                            *,
                            repeat: int = 1,
                            source: str = "city_timing_teacher") -> Dict[str, Any]:
    """Write focused governor city timing records as JSONL."""
    chosen_surfaces = list(surfaces or default_city_timing_surfaces())
    records = [
        surface_to_record(surface, source=source)
        for _ in range(max(1, int(repeat)))
        for surface in chosen_surfaces
    ]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(record, sort_keys=True) for record in records) + "\n"
    out.write_text(text, encoding="utf-8")
    return {"path": str(out), "records": len(records)}


def write_stage2_city_timing_trace(path: str | Path, *, repeat: int = 1) -> Dict[str, Any]:
    """Write post-third-city governor surfaces for Stage-2 BC training."""
    return write_city_timing_trace(
        path,
        [surface for surface in stage2_city_timing_surfaces()],
        repeat=repeat,
        source="stage2_city_timing_teacher",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="traces/training/teacher/governor_city_timing_teacher.jsonl")
    parser.add_argument("--repeat", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(write_city_timing_trace(args.out, repeat=args.repeat), indent=2))


if __name__ == "__main__":
    main()
