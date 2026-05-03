"""Tests for the local strategist contract repair path."""
from __future__ import annotations

from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.llm.goal_repair import local_contract_repair
from civrealm.civ_team.roles.base import RoleContext


def _ctx(observation=None, info=None):
    return RoleContext(
        observation=observation or {"city": {1: {"owner": 0}}, "unit": {}},
        info=info or {"turn": 1, "my_player_id": 0},
        blackboard=TeamBlackboard(civ_id=0),
        already_planned_actors=set(),
    )


def test_local_repair_renormalizes_drifted_weights():
    ctx = _ctx()
    repaired = local_contract_repair(
        {
            "expansion": 0.6,
            "military": 0.4,
            "tech": 0.4,
            "diplomacy": 0.4,
            "primary_rival": None,
            "stance": {},
            "tech_focus": ["Pottery"],
            "build_focus": ["Settlers"],
            "notes": "drifted",
        },
        ctx,
    )

    assert repaired is not None
    total = sum(repaired[key] for key in ("expansion", "military", "tech", "diplomacy"))
    assert 0.99 <= total <= 1.01


def test_local_repair_drops_invalid_stance_and_rival():
    ctx = _ctx()
    repaired = local_contract_repair(
        {
            "expansion": 0.5,
            "military": 0.2,
            "tech": 0.2,
            "diplomacy": 0.1,
            "primary_rival": 99,
            "stance": {"strategist": "cooperative", "99": "hostile"},
            "tech_focus": ["Pottery"],
            "build_focus": ["Settlers"],
            "notes": "no visible rivals",
        },
        ctx,
    )

    assert repaired is not None
    assert repaired["primary_rival"] is None
    assert repaired["stance"] == {}


def test_local_repair_strips_focus_label_leaks():
    ctx = _ctx()
    repaired = local_contract_repair(
        {
            "expansion": 0.5,
            "military": 0.2,
            "tech": 0.2,
            "diplomacy": 0.1,
            "primary_rival": None,
            "stance": {},
            "tech_focus": ["Pottery", "settlement_planner", "strategy"],
            "build_focus": ["Settlers", "treasury", "city_growth_executor"],
            "notes": "ok",
        },
        ctx,
    )

    assert repaired is not None
    assert repaired["tech_focus"] == ["Pottery"]
    assert repaired["build_focus"] == ["Settlers"]


def test_local_repair_refuses_all_zero_weights():
    ctx = _ctx()
    repaired = local_contract_repair(
        {
            "expansion": 0,
            "military": 0,
            "tech": 0,
            "diplomacy": 0,
            "primary_rival": None,
            "stance": {},
            "tech_focus": [],
            "build_focus": [],
            "notes": "zeros",
        },
        ctx,
    )

    assert repaired is None


def test_local_repair_lifts_military_under_visible_threat():
    observation = {
        "city": {1: {"owner": 0}},
        "unit": {},
        "others_unit": {7: {"owner": 5}, 8: {"owner": 5}},
        "others_player": {5: {"player_id": 5}},
    }
    ctx = _ctx(observation=observation)
    repaired = local_contract_repair(
        {
            "expansion": 0.7,
            "military": 0.05,
            "tech": 0.15,
            "diplomacy": 0.10,
            "primary_rival": None,
            "stance": {},
            "tech_focus": ["Pottery"],
            "build_focus": ["Settlers"],
            "notes": "under threat",
        },
        ctx,
    )

    assert repaired is not None
    assert repaired["primary_rival"] == 5
    assert repaired["military"] >= 0.30
    assert str(repaired["stance"].get(5, "")).lower() in {"hostile", "wary"}
