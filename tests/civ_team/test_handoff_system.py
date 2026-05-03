from civrealm.civ_team import CivTeam
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.architecture.handoff import (
    HandoffLedger,
    make_handoff,
    summarize_handoffs,
)


def test_handoff_ledger_enforces_sender_recipient_and_required_payload():
    ledger = HandoffLedger()

    ok = ledger.record(make_handoff(
        "strategist",
        "coordinator",
        "goal",
        1,
        {"goal": {"expansion": 0.5}},
    ))
    bad_sender = ledger.record(make_handoff(
        "governor",
        "coordinator",
        "goal",
        1,
        {"goal": {"expansion": 0.5}},
    ))
    missing_payload = ledger.record(make_handoff(
        "arbiter",
        "env",
        "action",
        1,
        {"action_tuple": ["city", 11, "produce Granary"]},
    ))

    assert ok.ok is True
    assert bad_sender.ok is False
    assert missing_payload.ok is False
    assert ledger.snapshot()["counts"]["kinds"]["goal"] == 1
    assert len(ledger.rejections) == 2


def test_blackboard_records_advisor_proposal_and_action_handoffs():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(3)

    bb.record_subagent_report(
        "city_plan",
        "assign production focus",
        {"city_count": 1, "plans": {"11": {"focus": "settler"}}},
        caller="governor",
    )
    bb.record_interaction(
        role_name="governor",
        ctrl_type="city",
        actor_id=11,
        action_name="produce Settlers",
        source="tensor_policy",
        score=0.8,
        urgency=0.2,
        proposal_count=1,
        legal_actions=["produce Settlers"],
    )

    snap = bb.handoff_snapshot()
    counts = snap["counts"]

    assert counts["kinds"]["advisor_report"] == 1
    assert counts["kinds"]["proposal"] == 1
    assert counts["kinds"]["action"] == 1
    assert counts["edges"]["city_plan->governor"] == 1
    assert counts["edges"]["governor->arbiter"] == 1
    assert counts["edges"]["arbiter->env"] == 1
    assert snap["rejections"] == []


def test_civteam_act_exposes_end_to_end_handoff_ledger():
    team = CivTeam(civ_id=0)
    obs = {
        "player": {0: {"player_id": 0, "government_name": "Despotism"}},
        "city": {11: {"owner": 0, "size": 3}},
        "unit": {},
        "others_player": {},
        "others_unit": {},
        "others_city": {},
    }
    info = {
        "turn": 2,
        "my_player_id": 0,
        "available_actions": {
            "city": {11: {"produce Settlers": True, "produce Granary": True}},
        },
    }

    action = team.act(obs, info)
    snapshot = team.snapshot()
    counts = snapshot["handoff_ledger"]["counts"]

    assert action is not None
    assert counts["kinds"]["observation"] >= 1
    assert counts["kinds"]["goal"] >= 1
    assert counts["kinds"]["advisor_report"] >= 1
    assert counts["kinds"]["proposal"] >= 1
    assert counts["kinds"]["action"] >= 1
    assert snapshot["handoff_ledger"]["rejections"] == []


def test_trace_records_summarize_required_handoff_chain():
    record = {
        "type": "action",
        "step_index": 7,
        "turn": 4,
        "role": "engineer",
        "source": "heuristic",
        "score": 0.5,
        "reason": "settle expansion site",
        "goal": {"expansion": 0.7},
        "subagent_reports": {
            "settlement_planner": {
                "purpose": "expansion planning",
                "report": {"posture": "execute_settlement"},
            }
        },
        "action": {
            "ctrl_type": "unit",
            "actor_id": 100,
            "action_name": "build city",
        },
        "action_tuple": ["unit", 100, "build city"],
        "legal_actions": ["build city", "move North"],
    }

    summary = summarize_handoffs([record])

    assert summary["ok"] is True
    assert summary["has_goal_handoff"] is True
    assert summary["has_proposal_handoff"] is True
    assert summary["has_action_handoff"] is True
    assert summary["counts"]["edges"]["engineer->arbiter"] == 1
    assert summary["counts"]["edges"]["arbiter->env"] == 1
