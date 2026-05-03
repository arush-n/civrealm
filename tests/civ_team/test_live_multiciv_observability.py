import json
from argparse import Namespace
from types import SimpleNamespace

from civrealm.civ_team.validation.live_multiciv import (
    _append_heartbeat,
    _append_trace_delta,
)


def test_live_multiciv_flushes_interaction_trace_deltas_without_duplicates(tmp_path):
    trace_out = tmp_path / "interaction.jsonl"
    args = Namespace(trace_out=str(trace_out))
    team = SimpleNamespace(
        blackboard=SimpleNamespace(
            interaction_trace=[
                {"kind": "action", "step": 1},
                {"kind": "memory", "step": 1},
            ]
        )
    )

    cursor = _append_trace_delta(args, team, 0)
    cursor = _append_trace_delta(args, team, cursor)
    team.blackboard.interaction_trace.append({"kind": "action", "step": 2})
    cursor = _append_trace_delta(args, team, cursor)

    rows = [
        json.loads(line)
        for line in trace_out.read_text(encoding="utf-8").splitlines()
    ]
    assert rows == [
        {"kind": "action", "step": 1},
        {"kind": "memory", "step": 1},
        {"kind": "action", "step": 2},
    ]
    assert cursor == 3


def test_live_multiciv_heartbeat_records_client_port(tmp_path):
    heartbeat_out = tmp_path / "heartbeat.jsonl"
    args = Namespace(
        heartbeat_out=str(heartbeat_out),
        mode="government_hybrid",
        seed=616,
        username="stage2bc",
        client_port=6307,
    )

    _append_heartbeat(args, "reset_start", 0, {"turn": 1}, started_at=None)

    row = json.loads(heartbeat_out.read_text(encoding="utf-8").strip())
    assert row["event"] == "reset_start"
    assert row["client_port"] == 6307
    assert row["mode"] == "government_hybrid"
