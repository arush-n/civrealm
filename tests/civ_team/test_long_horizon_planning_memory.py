from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.llm.swarm_runtime import build_swarm_context
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.strategy.planning_memory import (
    build_world_delta,
    refresh_long_horizon_state,
    update_doctrine_journal,
    update_plan_ledger,
)


def _ctx(turn=1, obs=None, info=None, blackboard=None):
    bb = blackboard or TeamBlackboard(civ_id=0)
    bb.begin_turn(turn)
    merged_info = {"turn": turn, "my_player_id": 0}
    merged_info.update(info or {})
    return RoleContext(
        observation=obs or {},
        info=merged_info,
        blackboard=bb,
        already_planned_actors=set(),
    )


def test_world_delta_summarizes_changes_between_strategist_refreshes():
    previous = build_world_delta(None, {"city": 1, "unit": 2, "others_unit": 0}, 1)
    current = build_world_delta(
        previous,
        {
            "city": 2,
            "unit": 3,
            "others_unit": 1,
            "others_city": 0,
            "others_player": 1,
        },
        6,
    )

    assert current["changes"]["city"] == 1
    assert current["changes"]["others_unit"] == 1
    assert current["high_stakes"] is True
    assert "Since last strategist refresh" in current["summary"]


def test_doctrine_journal_decays_stale_entries_and_adds_current_entry():
    old = {
        "entries": [
            {
                "entry_id": "doctrine:1:1",
                "turn": 1,
                "status": "active",
                "summary": "old plan",
            }
        ],
        "retired_count": 0,
    }
    goal = GoalVector(expansion_weight=0.7, military_weight=0.1).normalized()

    journal = update_doctrine_journal(old, goal, {"city": 1, "unit": 1}, turn=80)

    assert journal["retired_count"] == 1
    assert len(journal["entries"]) == 1
    assert journal["entries"][0]["domain"] == "expansion"
    assert journal["entries"][0]["decay"] == 1.0
    assert journal["entries"][0]["commitments"]


def test_plan_ledger_marks_milestones_hit_and_missed():
    goal = GoalVector(expansion_weight=0.8, tech_focus=["Pottery"]).normalized()
    ledger, signals = update_plan_ledger({}, goal, {"city": 1, "unit": 1}, turn=1)

    assert ledger["active_count"] >= 1
    assert signals == []

    ledger, signals = update_plan_ledger(
        ledger,
        goal,
        {"city": 3, "unit": 1},
        turn=21,
    )

    assert any(signal["status"] == "hit" for signal in signals)
    assert any(row["metric"] == "city_count" and row["status"] == "hit"
               for row in ledger["milestones"])

    military_goal = GoalVector(military_weight=0.8).normalized()
    ledger, _ = update_plan_ledger({}, military_goal, {"city": 2, "unit": 1}, turn=1)
    ledger, signals = update_plan_ledger(
        ledger,
        military_goal,
        {"city": 2, "unit": 1},
        turn=16,
    )

    assert any(signal["status"] == "missed" for signal in signals)


def test_refresh_long_horizon_state_writes_blackboard_and_memory():
    bb = TeamBlackboard(civ_id=0)
    ctx = _ctx(
        turn=2,
        blackboard=bb,
        obs={
            "city": {11: {"owner": 0}},
            "unit": {101: {"owner": 0}},
        },
    )
    goal = GoalVector(expansion_weight=0.75, tech_focus=["Pottery"]).normalized()

    refresh = refresh_long_horizon_state(ctx, goal)

    assert bb.world_delta["kind"].endswith(".v1")
    assert bb.doctrine_journal["entries"]
    assert bb.plan_ledger["milestones"]
    assert refresh["plan_ledger"] == bb.plan_ledger
    assert bb.metrics["strategic_memory.refresh"] == 1.0
    assert "strategic_memory" in bb.memory.namespace_owners


def test_swarm_context_exposes_long_horizon_tools_to_strategist():
    bb = TeamBlackboard(civ_id=0)
    bb.set_shared_state(
        "world_delta",
        {"summary": "city +1", "changes": {"city": 1}},
        "strategist",
    )
    bb.set_shared_state(
        "doctrine_journal",
        {"entries": [{"summary": "settle third city", "turn": 1}]},
        "strategist",
    )
    bb.set_shared_state(
        "plan_ledger",
        {"milestones": [{"id": "city_count", "status": "planned"}]},
        "strategist",
    )
    context = build_swarm_context(
        _ctx(blackboard=bb),
        "strategist",
        requested_tools=[
            "world_delta",
            "doctrine_journal",
            "plan_ledger",
            "cities_at_risk",
            "border_pressure",
        ],
    )

    assert context["tools"]["world_delta"]["summary"] == "city +1"
    assert context["tools"]["doctrine_journal"]["entries"][0]["summary"] == "settle third city"
    assert context["tools"]["plan_ledger"]["milestones"][0]["id"] == "city_count"
    assert "cities_at_risk" in context["tools"]
    assert "border_pressure" in context["tools"]
