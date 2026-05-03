"""Tests for the strategist primary-rival dossier helper."""
from __future__ import annotations

from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.foreign_relations import ForeignRelation
from civrealm.civ_team.foreign_relations import update_foreign_relations
from civrealm.civ_team.llm.opponent_dossier import (
    all_rival_dossiers,
    primary_rival_dossier,
)


def test_dossier_is_empty_when_no_visible_rivals():
    bb = TeamBlackboard(civ_id=0)
    assert primary_rival_dossier(bb) == ""
    assert all_rival_dossiers(bb) == []


def test_dossier_picks_highest_threat_rival():
    bb = TeamBlackboard(civ_id=0)
    bb.foreign_relations = {
        2: ForeignRelation(player_id=2, threat=0.2, trust=0.6, stance="neutral"),
        3: ForeignRelation(player_id=3, threat=0.85, trust=0.1, stance="hostile",
                           visible_units=4, visible_cities=2,
                           evidence=["units crossed border", "warriors stacked"]),
    }

    text = primary_rival_dossier(bb)

    assert "Primary rival dossier P3" in text
    assert "threat=0.85" in text
    assert "stance=hostile" in text
    assert "visible_units=4" in text
    assert "evidence:" in text


def test_dossier_can_target_specific_rival():
    bb = TeamBlackboard(civ_id=0)
    bb.foreign_relations = {
        2: ForeignRelation(player_id=2, threat=0.2, trust=0.6, stance="neutral"),
        3: ForeignRelation(player_id=3, threat=0.85, stance="hostile"),
    }

    text = primary_rival_dossier(bb, player_id=2)

    assert "Primary rival dossier P2" in text
    assert "threat=0.20" in text


def test_all_dossiers_returns_top_n_by_threat():
    bb = TeamBlackboard(civ_id=0)
    bb.foreign_relations = {
        1: ForeignRelation(player_id=1, threat=0.1),
        2: ForeignRelation(player_id=2, threat=0.4),
        3: ForeignRelation(player_id=3, threat=0.9),
    }

    rendered = all_rival_dossiers(bb, limit=2)

    assert len(rendered) == 2
    assert "P3" in rendered[0]
    assert "P2" in rendered[1]


def test_foreign_relation_threat_samples_feed_dossier_trend():
    bb = TeamBlackboard(civ_id=0)
    update_foreign_relations(
        bb,
        {"turn": 1, "my_player_id": 0},
        {
            "player": {
                0: {"player_id": 0, "score": 80, "is_alive": True},
                2: {
                    "player_id": 2,
                    "score": 90,
                    "is_alive": True,
                    "love": 10,
                },
            },
            "dipl": {2: {"diplomatic_state": "peace"}},
            "unit": {},
            "city": {},
        },
    )
    update_foreign_relations(
        bb,
        {"turn": 2, "my_player_id": 0},
        {
            "player": {
                0: {"player_id": 0, "score": 80, "is_alive": True},
                2: {
                    "player_id": 2,
                    "score": 140,
                    "is_alive": True,
                    "love": -80,
                },
            },
            "dipl": {2: {"diplomatic_state": "war"}},
            "unit": {
                200: {"owner": 2},
                201: {"owner": 2},
                202: {"owner": 2},
            },
            "city": {20: {"owner": 2}},
        },
    )

    records = bb.memory.query(namespace="foreign_relations.threats", limit=4)
    text = primary_rival_dossier(bb, player_id=2)

    assert len(records) >= 2
    assert "Primary rival dossier P2" in text
    assert "trend=rising" in text
