import json
import time
from argparse import Namespace

from civrealm.civ_team.validation.live_multiciv import (
    _append_heartbeat,
    _close_env_with_timeout,
    build_growth_report,
    compact_growth_record,
    summarize_growth_step,
)


def test_growth_step_uses_controller_players_and_owner_counts():
    obs = {
        "player": {
            0: {"player_id": 0, "score": 12, "is_alive": True},
            1: {"player_id": 1, "score": 9, "is_alive": True},
        },
        "city": {10: {"owner": 0}, 20: {"owner": 1}},
        "unit": {100: {"owner": 0}, 101: {"owner": 1}},
    }
    info = {"turn": 4, "my_player_id": 0}
    team_snapshot = {
        "goals": {"expansion": 0.7, "military": 0.1, "tech": 0.1, "diplomacy": 0.1},
        "council": [{"agenda_domain": "expansion", "winner": {"proposal_id": "wide"}}],
        "foreign_relations": {"1": {"stance": "watch"}},
        "metrics": {"source_action.heuristic": 3.0, "role_action.governor": 2.0},
        "events": ["T4 governor[heuristic] -> city:10:produce Settlers"],
    }
    controller = {
        "my_player_id": 0,
        "players": [
            {"player_id": 0, "score": 12, "is_alive": True, "is_ai": False},
            {"player_id": 1, "score": 9, "is_alive": True, "is_ai": True},
            {"player_id": 2, "score": 8, "is_alive": True, "is_ai": True},
            {"player_id": 3, "score": 7, "is_alive": True, "is_ai": True},
        ],
        "city_counts_by_owner": {"0": 1, "1": 1, "2": 1, "3": 1},
        "unit_counts_by_owner": {"0": 2, "1": 1, "2": 1, "3": 1},
    }

    row = summarize_growth_step(
        3, obs, info, team_snapshot, ("city", 10, "produce Settlers"), 1.0,
        controller,
    )

    assert row["player_count"] == 4
    assert row["ai_count"] == 3
    assert row["own_city_count"] == 1
    assert row["known_foreign_city_count"] == 3
    assert row["own_unit_count"] == 2
    assert row["known_foreign_unit_count"] == 3
    assert row["source_counts"] == {"heuristic": 3.0}
    assert row["latest_council"]["agenda_domain"] == "expansion"


def test_compact_growth_record_keeps_gate_fields_and_drops_heavy_state():
    row = {
        "step": 12,
        "turn": 5,
        "reward": 1,
        "action": ["city", 10, "produce Settlers"],
        "my_player_id": 0,
        "player_count": 4,
        "ai_count": 3,
        "players": [{"large": "omitted"}],
        "own_city_count": 2,
        "own_unit_count": 5,
        "wonder_count": 1,
        "known_foreign_city_count": 1,
        "known_foreign_unit_count": 2,
        "city_counts_by_owner": {"0": 2, "1": 1},
        "unit_counts_by_owner": {"0": 5, "1": 2},
        "source_counts": {"tensor_policy": 8.0},
        "role_counts": {"governor": 2.0},
        "goal": {
            "expansion": 0.6,
            "military": 0.1,
            "tech": 0.2,
            "diplomacy": 0.1,
            "notes": "large natural language note",
        },
        "latest_council": {"agenda_domain": "expansion", "winner": {"large": "omitted"}},
        "recent_events": ["large trace text"],
    }

    compact = compact_growth_record(row)

    assert compact["own_city_count"] == 2
    assert compact["wonders"] == 1
    assert compact["wonder_count"] == 1
    assert compact["source_counts"] == {"tensor_policy": 8.0}
    assert compact["goal"] == {
        "expansion": 0.6,
        "military": 0.1,
        "tech": 0.2,
        "diplomacy": 0.1,
    }
    assert compact["latest_agenda"] == "expansion"
    assert "players" not in compact
    assert "recent_events" not in compact


def test_live_heartbeat_writes_phase_breadcrumbs(tmp_path, monkeypatch):
    monkeypatch.setenv("CIVTEAM_BC_EXECUTOR_CKPT", "candidate.pt")
    path = tmp_path / "heartbeat.jsonl"
    args = Namespace(
        heartbeat_out=str(path),
        mode="government_hybrid",
        seed=616,
        username="stage2bc",
    )

    _append_heartbeat(
        args,
        "step_start",
        7,
        {"turn": 4},
        action=("unit", 9, "move North"),
        extra={"reward": 0},
        started_at=time.monotonic(),
    )

    row = json.loads(path.read_text(encoding="utf-8").strip())
    assert row["event"] == "step_start"
    assert row["step"] == 7
    assert row["turn"] == 4
    assert row["action"] == ["unit", 9, "move North"]
    assert row["checkpoint"] == "candidate.pt"


def test_close_env_with_timeout_writes_breadcrumb(tmp_path):
    path = tmp_path / "heartbeat.jsonl"
    args = Namespace(
        heartbeat_out=str(path),
        mode="government_hybrid",
        seed=616,
        username="stage2bc",
        close_timeout=0.01,
    )

    class SlowCloseEnv:
        def close(self):
            time.sleep(0.2)

    _close_env_with_timeout(
        SlowCloseEnv(),
        args,
        0,
        {"turn": 0},
        started_at=time.monotonic(),
    )

    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["event"] for row in rows] == ["close_start", "close_timeout"]


def test_growth_report_rejects_missing_base_ai_civs():
    rows = [
        {
            "turn": 1,
            "player_count": 2,
            "ai_count": 1,
            "source_counts": {"heuristic": 1.0},
            "role_counts": {"utility": 1.0},
            "foreign_relation_count": 1,
        }
    ]

    report = build_growth_report(
        "heuristic",
        configured_civs=4,
        records=rows,
        team_snapshot={"council": []},
        game_results={},
        done_reason="max_turns",
    )

    assert report["ok"] is False
    assert "observed only 2 civilizations" in report["errors"][0]


def test_growth_report_accepts_four_civ_ai_fill():
    rows = [
        {
            "step": 1,
            "turn": 1,
            "action": ["city", 10, "produce Settlers"],
            "player_count": 4,
            "ai_count": 3,
            "source_counts": {"heuristic": 4.0},
            "role_counts": {"governor": 2.0, "utility": 2.0},
            "foreign_relation_count": 3,
        },
        {
            "step": 2,
            "turn": 2,
            "action": None,
            "player_count": 4,
            "ai_count": 3,
            "source_counts": {"heuristic": 8.0},
            "role_counts": {"governor": 3.0, "utility": 5.0},
            "foreign_relation_count": 3,
        },
    ]

    report = build_growth_report(
        "heuristic",
        configured_civs=4,
        records=rows,
        team_snapshot={"council": [{"agenda_domain": "expansion"}]},
        game_results={"turn": 2},
        done_reason="max_turns",
        scorelog={
            "players": {
                0: {"name": "CivTeam", "start_turn": 1},
                1: {"name": "AI One", "start_turn": 1},
                2: {"name": "AI Two", "start_turn": 1},
                3: {"name": "AI Three", "start_turn": 1},
            },
            "turns": {1: "4000 BC", 2: "3950 BC"},
            "evaluations": {
                "score": {0: [0, 3], 1: [0, 2], 2: [0, 2], 3: [0, 1]},
                "cities": {0: [1, 2], 1: [1, 1], 2: [1, 1], 3: [1, 1]},
                "wonders": {0: [0, 1], 1: [0, 0], 2: [0, 0], 3: [0, 0]},
            },
        },
    )

    assert report["ok"] is True
    assert report["observed_player_count_max"] == 4
    assert report["interaction_summary"]["source_totals"] == {"heuristic": 8.0}
    assert report["interaction_summary"]["council_agendas"] == {"expansion": 1}
    assert report["action_summary"] == {
        "env_steps": 2,
        "selected_actions": 1,
        "null_actions": 1,
        "null_action_rate": 0.5,
        "turn_boundary_null_actions": 1,
        "idle_null_actions": 0,
        "idle_null_action_rate": 0.0,
        "null_action_steps_sample": [2],
        "idle_null_action_steps_sample": [],
    }
    assert report["scorelog_summary"]["available"] is True
    assert report["scorelog_summary"]["players"][0]["cities"]["delta"] == 1
    assert report["scorelog_summary"]["players"][0]["wonders"]["last"] == 1
    assert report["scorelog_summary"]["players"][0]["wonders"]["first_positive_turn"] == 2
