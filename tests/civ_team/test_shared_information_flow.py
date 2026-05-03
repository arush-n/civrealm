from civrealm.civ_team import CivTeam
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.architecture.information_flow import (
    InformationFlowBus,
    InformationSignal,
    publish_blackboard_state,
    summarize_information_flow,
)


def test_information_bus_enforces_channel_ownership_and_ttl():
    bus = InformationFlowBus()
    accepted = bus.publish(InformationSignal(
        channel="env.state",
        sender="env",
        turn=3,
        payload={"cities": 1},
    ))
    rejected = bus.publish(InformationSignal(
        channel="brain.goal",
        sender="governor",
        turn=3,
        payload={"expansion": 1.0},
    ))

    assert accepted.ok is True
    assert rejected.ok is False
    assert bus.read("governor", turn=3, channels=["env.state"])
    assert bus.read("governor", turn=5, channels=["env.state"]) == []
    assert bus.rejections[-1]["reason"] == "'governor' cannot write 'brain.goal'"


def test_blackboard_publishes_shared_env_goal_and_advisor_state():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(4)
    obs = {"city": {11: {"owner": 0, "size": 2}}, "unit": {}}
    info = {
        "turn": 4,
        "my_player_id": 0,
        "available_actions": {
            "city": {11: {"produce Settlers": True, "produce Granary": True}},
        },
    }

    publish_blackboard_state(bb.information_bus, bb, obs, info)
    bb.record_subagent_report(
        "city_plan",
        "assign production focus",
        {"plans": {"11": {"focus": "settler"}}},
        caller="coordinator",
    )

    governor_signals = bb.read_signals("governor", channels=[
        "env.state",
        "env.legal_actions",
        "brain.goal",
        "advisor.report",
    ])
    channels = {signal.channel for signal in governor_signals}

    assert {"env.state", "env.legal_actions", "brain.goal", "advisor.report"} <= channels
    assert bb.metrics["infoflow.publish.advisor.report"] == 1.0
    assert bb.metrics["infoflow.read.governor"] == 1.0


def test_action_trace_reconstructs_agent_to_agent_and_tensor_context_signals():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(6)
    record = bb.record_interaction(
        role_name="governor",
        ctrl_type="city",
        actor_id=11,
        action_name="produce Settlers",
        source="tensor_policy",
        score=0.91,
        urgency=0.3,
        proposal_count=2,
        reason="city plan requests expansion",
        legal_actions=["produce Settlers", "produce Granary"],
        proposal_extra={"ownership": {"ok": True}, "fusion": {"selected": True}},
    )

    arbiter_signals = bb.read_signals("arbiter", channels=["role.proposal"])
    tensor_signals = bb.read_signals("tensor_policy", channels=["tensor.context"])
    grounding = bb.read_signals("auditor", channels=["safety.grounding"])
    summary = summarize_information_flow([record])

    assert arbiter_signals[0].payload["action"]["action_name"] == "produce Settlers"
    assert tensor_signals[0].payload["goal"]["expansion"] == 0.25
    assert grounding[0].payload["ownership"]["ok"] is True
    assert summary["ok"] is True
    assert summary["has_env_to_agent"] is True
    assert summary["has_agent_to_agent"] is True
    assert summary["has_brain_to_tensor"] is True


def test_civteam_snapshot_exposes_shared_information_flow_after_act():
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
        "turn": 1,
        "my_player_id": 0,
        "available_actions": {
            "city": {11: {"produce Settlers": True, "produce Granary": True}},
        },
    }

    action = team.act(obs, info)
    snapshot = team.snapshot()
    flow = snapshot["information_flow"]
    channels = flow["counts"]["channels"]

    assert action is not None
    assert action[0] == "city"
    assert action[1] == 11
    assert channels["env.state"] >= 1
    assert channels["env.legal_actions"] >= 1
    assert channels["brain.goal"] >= 1
    assert channels["advisor.report"] >= 1
    assert channels["role.proposal"] >= 1
