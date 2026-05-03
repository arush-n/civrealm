"""Focused expansion timing demonstrations for third-city executor training."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from civrealm.civ_team.train.city_timing_traces import (
    default_city_timing_surfaces,
    stage2_city_timing_surfaces,
    surface_to_record,
)


@dataclass(frozen=True)
class SettlementSurface:
    """One unit-action surface where expansion intent should shape execution."""

    name: str
    turn: int
    unit_id: int
    unit_type: str
    city_count: int
    expansion: float
    military: float
    legal_actions: List[str]
    target_action: str
    max_threat: float = 0.0
    x: Optional[int] = None
    y: Optional[int] = None
    target_x: Optional[int] = None
    target_y: Optional[int] = None
    last_move: str = ""
    in_flight_settlers: int = 0
    settler_queue_count: int = 0
    target_city_floor: int = 3
    at_target_site: bool = False
    gold_for_buy: bool = False


def default_settlement_surfaces() -> List[SettlementSurface]:
    """Return curated unit surfaces that target third-city timing."""
    return [
        SettlementSurface(
            name="safe_settler_found_city",
            turn=8,
            unit_id=201,
            unit_type="Settlers",
            city_count=2,
            expansion=0.72,
            military=0.10,
            legal_actions=["build city", "move North", "plant", "cultivate"],
            target_action="build city",
        ),
        SettlementSurface(
            name="safe_settler_move_to_site",
            turn=6,
            unit_id=202,
            unit_type="Settlers",
            city_count=1,
            expansion=0.70,
            military=0.12,
            legal_actions=["move NorthEast", "move South", "plant", "cultivate"],
            target_action="move NorthEast",
        ),
        SettlementSurface(
            name="second_settler_continue_frontier",
            turn=12,
            unit_id=203,
            unit_type="Settlers",
            city_count=2,
            expansion=0.62,
            military=0.18,
            legal_actions=["move West", "move SouthWest", "plant", "irrigation"],
            target_action="move West",
        ),
        SettlementSurface(
            name="moderate_threat_settler_continue_frontier",
            turn=15,
            unit_id=206,
            unit_type="Settlers",
            city_count=2,
            expansion=0.68,
            military=0.28,
            max_threat=0.38,
            legal_actions=["move West", "move South", "fortify", "plant"],
            target_action="move West",
        ),
        SettlementSurface(
            name="late_safe_third_city_found_now",
            turn=18,
            unit_id=207,
            unit_type="Settlers",
            city_count=2,
            expansion=0.70,
            military=0.24,
            max_threat=0.30,
            legal_actions=["build city", "move North", "fortify"],
            target_action="build city",
        ),
        SettlementSurface(
            name="threatened_settler_do_not_found",
            turn=9,
            unit_id=204,
            unit_type="Settlers",
            city_count=2,
            expansion=0.45,
            military=0.55,
            max_threat=0.70,
            legal_actions=["build city", "move East", "fortify"],
            target_action="move East",
        ),
        SettlementSurface(
            name="worker_improves_after_two_cities",
            turn=10,
            unit_id=205,
            unit_type="Workers",
            city_count=2,
            expansion=0.48,
            military=0.12,
            legal_actions=["plant", "cultivate", "move North"],
            target_action="plant",
        ),
    ]


def stage2_settlement_surfaces() -> List[SettlementSurface]:
    """Return post-third-city unit surfaces for fourth-city timing."""
    return [
        SettlementSurface(
            name="late_third_city_settler_found_now",
            turn=16,
            unit_id=300,
            unit_type="Settlers",
            city_count=2,
            expansion=0.66,
            military=0.18,
            max_threat=0.22,
            legal_actions=["build city", "move North", "plant", "fortify"],
            target_action="build city",
        ),
        SettlementSurface(
            name="third_city_settler_founds_fourth_city",
            turn=24,
            unit_id=301,
            unit_type="Settlers",
            city_count=3,
            expansion=0.62,
            military=0.14,
            max_threat=0.18,
            legal_actions=["build city", "move North", "fortify", "plant"],
            target_action="build city",
        ),
        SettlementSurface(
            name="third_city_settler_moves_to_fourth_site",
            turn=22,
            unit_id=302,
            unit_type="Settlers",
            city_count=3,
            expansion=0.66,
            military=0.12,
            max_threat=0.20,
            legal_actions=["move NorthWest", "move South", "plant", "fortify"],
            target_action="move NorthWest",
        ),
        SettlementSurface(
            name="third_city_settler_avoids_worker_jobs",
            turn=23,
            unit_id=305,
            unit_type="Settlers",
            city_count=3,
            expansion=0.64,
            military=0.12,
            max_threat=0.18,
            legal_actions=["move East", "build road", "plant", "fortify"],
            target_action="move East",
        ),
        SettlementSurface(
            name="post_third_settler_corrects_backtrack_to_fourth_site",
            turn=28,
            unit_id=306,
            unit_type="Settlers",
            city_count=3,
            expansion=0.64,
            military=0.12,
            max_threat=0.18,
            legal_actions=["move West", "move East", "plant", "build road"],
            target_action="move West",
            x=12,
            y=20,
            target_x=9,
            target_y=20,
            last_move="move East",
            in_flight_settlers=1,
            settler_queue_count=1,
            target_city_floor=5,
        ),
        SettlementSurface(
            name="post_fourth_settler_angles_to_fifth_site",
            turn=36,
            unit_id=307,
            unit_type="Settlers",
            city_count=4,
            expansion=0.58,
            military=0.14,
            max_threat=0.18,
            legal_actions=["move SouthWest", "move West", "plant", "fortify"],
            target_action="move SouthWest",
            x=8,
            y=18,
            target_x=6,
            target_y=21,
            last_move="move West",
            in_flight_settlers=1,
            settler_queue_count=1,
            target_city_floor=5,
        ),
        SettlementSurface(
            name="post_fourth_no_reliable_target_keep_settler_moving",
            turn=36,
            unit_id=309,
            unit_type="Settlers",
            city_count=4,
            expansion=0.56,
            military=0.14,
            max_threat=0.16,
            legal_actions=["move West", "move SouthWest", "plant", "keep activity"],
            target_action="move West",
            x=12,
            y=20,
            last_move="move SouthWest",
            in_flight_settlers=1,
            settler_queue_count=0,
            target_city_floor=5,
        ),
        SettlementSurface(
            name="post_fourth_no_reliable_target_avoid_worker_jobs",
            turn=37,
            unit_id=310,
            unit_type="Settlers",
            city_count=4,
            expansion=0.55,
            military=0.16,
            max_threat=0.18,
            legal_actions=["move SouthWest", "plant", "cultivate", "fortify"],
            target_action="move SouthWest",
            x=11,
            y=20,
            last_move="move West",
            in_flight_settlers=1,
            settler_queue_count=0,
            target_city_floor=5,
        ),
        SettlementSurface(
            name="post_fourth_settler_founds_fifth_city",
            turn=37,
            unit_id=308,
            unit_type="Settlers",
            city_count=4,
            expansion=0.56,
            military=0.14,
            max_threat=0.18,
            legal_actions=["build city", "move West", "plant", "fortify"],
            target_action="build city",
            x=6,
            y=21,
            target_x=6,
            target_y=21,
            last_move="move SouthWest",
            in_flight_settlers=1,
            settler_queue_count=1,
            target_city_floor=5,
            at_target_site=True,
        ),
        SettlementSurface(
            name="moderate_threat_fourth_settler_keeps_distance",
            turn=26,
            unit_id=303,
            unit_type="Settlers",
            city_count=3,
            expansion=0.52,
            military=0.34,
            max_threat=0.42,
            legal_actions=["build city", "move West", "move East", "fortify"],
            target_action="move West",
        ),
        SettlementSurface(
            name="four_cities_worker_connects_core",
            turn=30,
            unit_id=304,
            unit_type="Workers",
            city_count=4,
            expansion=0.32,
            military=0.10,
            max_threat=0.15,
            legal_actions=["build road", "irrigation", "move North", "plant"],
            target_action="build road",
        ),
    ]


def surface_to_unit_record(surface: SettlementSurface,
                           *,
                           source: str = "expansion_timing_teacher") -> Dict[str, Any]:
    """Convert one settlement surface into the action-trace training schema."""
    record = {
        "type": "action",
        "turn": surface.turn,
        "role": "engineer",
        "source": source,
        "goal": {
            "expansion": surface.expansion,
            "military": surface.military,
            "tech": 0.12,
            "diplomacy": 0.06,
            "build_focus": ["Settlers", "Workers", "Granary"],
            "notes": f"third-city timing surface: {surface.name}",
        },
        "fronts": {"max_threat": surface.max_threat, "mean_trust": 0.5},
        "strategic_flags": {"need_defense": surface.max_threat >= 0.5},
        "environment_frame": {
            "phase": "expansion",
            "pressures": {
                "expansion": surface.expansion,
                "defense": surface.max_threat,
                "development": surface.expansion,
            },
            "affordances": {"can_found_city": "build city" in surface.legal_actions},
            "facts": {
                "cities": surface.city_count,
                "units": 4,
                "in_flight_settlers": surface.in_flight_settlers,
                "settler_queue_count": surface.settler_queue_count,
                "target_city_floor": surface.target_city_floor,
                "gold_for_buy": surface.gold_for_buy,
            },
            "tensor_directives": {
                "engineer": [
                    (
                        "settle_fourth_city"
                        if surface.city_count >= 3 and surface.unit_type == "Settlers"
                        else "settle_third_city"
                    ),
                    "avoid_worker_jobs_for_settlers",
                    "connect_cities",
                ]
            },
        },
        "actor_context": {
            "actor_kind": "unit",
            "unit_id": surface.unit_id,
            "unit_name": surface.unit_type,
            "unit_type": surface.unit_type,
            "city_count": surface.city_count,
            "unit_position": (
                {"x": surface.x, "y": surface.y}
                if surface.x is not None and surface.y is not None
                else {}
            ),
            "target_position": (
                {"x": surface.target_x, "y": surface.target_y}
                if surface.target_x is not None and surface.target_y is not None
                else {}
            ),
            "last_move": surface.last_move,
            "in_flight_settlers": surface.in_flight_settlers,
            "settler_queue_count": surface.settler_queue_count,
            "target_city_floor": surface.target_city_floor,
            "gold_for_buy": surface.gold_for_buy,
            "at_target_site": surface.at_target_site,
        },
        "candidate_legal_actions": list(surface.legal_actions),
        "action": {
            "ctrl_type": "unit",
            "actor_id": surface.unit_id,
            "action_name": surface.target_action,
        },
        "legal_actions": list(surface.legal_actions),
    }
    if str(source).startswith("stage2"):
        record["stage"] = "2"
        record["training_stage"] = "stage2"
    return record


def write_expansion_timing_trace(path: str | Path, *, repeat: int = 1) -> Dict[str, Any]:
    """Write combined engineer settlement and governor city-growth examples."""
    records: List[Dict[str, Any]] = []
    for _ in range(max(1, int(repeat))):
        records.extend(surface_to_unit_record(surface) for surface in default_settlement_surfaces())
        records.extend(
            surface_to_record(surface, source="expansion_timing_teacher")
            for surface in default_city_timing_surfaces()
        )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(record, sort_keys=True) for record in records) + "\n",
        encoding="utf-8",
    )
    return {"path": out.as_posix(), "records": len(records)}


def write_stage2_expansion_timing_trace(path: str | Path, *, repeat: int = 1) -> Dict[str, Any]:
    """Write combined fourth-city unit and post-third-city city-production examples."""
    records: List[Dict[str, Any]] = []
    for _ in range(max(1, int(repeat))):
        records.extend(
            surface_to_unit_record(surface, source="stage2_expansion_timing_teacher")
            for surface in stage2_settlement_surfaces()
        )
        records.extend(
            surface_to_record(surface, source="stage2_expansion_timing_teacher")
            for surface in stage2_city_timing_surfaces()
        )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(record, sort_keys=True) for record in records) + "\n",
        encoding="utf-8",
    )
    return {"path": out.as_posix(), "records": len(records)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="traces/training/teacher/expansion_timing_teacher.jsonl")
    parser.add_argument("--repeat", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(write_expansion_timing_trace(args.out, repeat=args.repeat), indent=2))


if __name__ == "__main__":
    main()
