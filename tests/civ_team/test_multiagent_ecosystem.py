from dataclasses import replace

from civrealm.civ_team.architecture.ecosystem import (
    CouncilProposal,
    advance_succession,
    default_ecosystem,
    run_council_vote,
    validate_ecosystem,
)
from civrealm.civ_team.architecture.council_router import (
    agenda_from_goal,
    live_role_handoffs,
    proposals_for_goal,
)
from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.civ_team import CivTeam
from civrealm.civ_team.memory import AgentMemoryStore
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.roles.strategist import StrategistRole


def test_ecosystem_has_many_separated_offices_and_executor_surfaces():
    state = default_ecosystem()

    result = validate_ecosystem(state)

    assert result["ok"] is True
    assert result["identity_id"] == "ada_compact"
    assert result["office_count"] >= 12
    assert "war_minister" in result["voting_offices"]
    assert "military_executor" in result["executor_offices"]
    assert result["covered_executor_surfaces"] == [
        "city",
        "civilian_unit",
        "gov",
        "military_unit",
    ]
    for office in result["executor_offices"]:
        assert office not in result["voting_offices"]


def test_office_holders_have_deterministic_personality_and_ambition():
    first = default_ecosystem(seed="society-a")
    second = default_ecosystem(seed="society-a")
    third = default_ecosystem(seed="society-b")

    chair = first.holders["strategist_chair"]

    assert chair.personality
    assert set(chair.personality) == {
        "openness",
        "discipline",
        "coalition",
        "honor",
        "power_drive",
    }
    assert chair.faction
    assert chair.temperament
    assert chair.ambition
    assert first.holders["strategist_chair"].as_dict() == second.holders["strategist_chair"].as_dict()
    assert first.holders["strategist_chair"].as_dict() != third.holders["strategist_chair"].as_dict()


def test_council_vote_is_macro_only_and_hands_off_to_executors():
    state = default_ecosystem()
    decision = run_council_vote(
        state,
        "expansion",
        (
            CouncilProposal(
                "frontier_push",
                "frontier_commissioner",
                "expansion",
                "expansion",
                "Expand through settlement while relations remain calm.",
                executor_roles=("engineer_executor", "governor_executor"),
                risk=0.2,
                identity_alignment=0.95,
            ),
            CouncilProposal(
                "illegal_unit_order",
                "war_minister",
                "expansion",
                "military",
                "Move one unit directly from council.",
                executor_roles=("military_executor",),
                env_ctrl_type="unit",
            ),
        ),
    )

    assert decision.winner.proposal_id == "frontier_push"
    assert decision.rejected_proposals[0]["reason"] == "council proposals cannot be env actions"
    assert {row["recipient"] for row in decision.executor_handoffs} == {
        "engineer_executor",
        "governor_executor",
    }
    assert all("ctrl_type" not in row for row in decision.executor_handoffs)
    assert {vote.voter for vote in decision.votes}.issubset(
        set(validate_ecosystem(state)["voting_offices"])
    )


def test_war_council_can_select_force_without_collapsing_into_env_action():
    state = default_ecosystem()
    decision = run_council_vote(
        state,
        "war",
        (
            CouncilProposal(
                "border_pressure",
                "war_minister",
                "war",
                "military",
                "Apply controlled pressure at the border.",
                executor_roles=("military_executor", "economy_executor"),
                risk=0.35,
                identity_alignment=0.8,
            ),
            CouncilProposal(
                "stand_down",
                "foreign_minister",
                "war",
                "diplomacy",
                "Avoid pressure and seek talks.",
                executor_roles=("economy_executor",),
                risk=0.05,
                identity_alignment=0.75,
            ),
        ),
    )

    assert decision.agenda_domain == "war"
    assert decision.winner.proposal_id in {"border_pressure", "stand_down"}
    assert decision.winner.env_ctrl_type == ""
    assert decision.executor_handoffs


def test_office_memory_namespaces_reject_sideways_overwrites():
    state = default_ecosystem()
    store = AgentMemoryStore()
    namespace = state.offices["frontier_commissioner"].memory_namespace

    first = store.upsert(
        namespace,
        "settlement_note",
        {"text": "Frontier office owns this note."},
        writer="frontier_commissioner",
        turn=0,
    )
    second = store.upsert(
        namespace,
        "settlement_note",
        {"text": "War office should not overwrite this."},
        writer="war_minister",
        turn=1,
    )

    assert first.ok is True
    assert second.ok is False
    assert "owned" in second.reason


def test_succession_replaces_holder_without_replacing_office_or_identity():
    state = default_ecosystem()
    holders = dict(state.holders)
    old = replace(holders["war_minister"], age=72, name="Ada Old War Minister")
    holders["war_minister"] = old
    state = replace(state, holders=holders)

    next_state = advance_succession(state, years=1, retirement_age=72)
    new_holder = next_state.holders["war_minister"]

    assert next_state.identity_id == state.identity_id
    assert next_state.offices["war_minister"] == state.offices["war_minister"]
    assert new_holder.name != old.name
    assert new_holder.predecessor == "Ada Old War Minister"
    assert 32 <= new_holder.age <= 61
    assert new_holder.tenure == 0
    assert new_holder.personality
    assert new_holder.faction
    assert new_holder.ambition


def test_blackboard_advances_society_on_elapsed_game_turns():
    bb = TeamBlackboard()
    holders = dict(bb.ecosystem.holders)
    old = replace(holders["science_minister"], age=72, name="Ada Old Science Minister")
    holders["science_minister"] = old
    bb.ecosystem = replace(bb.ecosystem, holders=holders)

    bb.begin_turn(10)

    successor = bb.ecosystem.holders["science_minister"]
    assert successor.name != "Ada Old Science Minister"
    assert successor.predecessor == "Ada Old Science Minister"
    assert bb.metrics["society.succession.science_minister"] == 1.0
    assert any("succession: science_minister" in event for event in bb.recent_events)


def test_council_router_maps_goal_vectors_to_macro_agendas_and_live_roles():
    expansion = GoalVector(expansion_weight=0.7, military_weight=0.1,
                           tech_weight=0.1, diplomacy_weight=0.1).normalized()
    war = GoalVector(expansion_weight=0.1, military_weight=0.7,
                     tech_weight=0.1, diplomacy_weight=0.1).normalized()

    assert agenda_from_goal(expansion) == "expansion"
    assert agenda_from_goal(war) == "war"

    decision = run_council_vote(
        default_ecosystem(),
        "expansion",
        proposals_for_goal(expansion, "expansion"),
    )
    handoffs = live_role_handoffs(decision)

    assert decision.winner.proposal_id in {"frontier_push", "domestic_consolidation"}
    assert {row["recipient"] for row in handoffs}.issubset(
        {"engineer", "governor", "economy"}
    )
    assert all(row["kind"] == "macro_directive" for row in handoffs)


def test_council_router_respects_strong_military_commitment():
    goal = GoalVector(
        expansion_weight=0.05,
        military_weight=0.85,
        tech_weight=0.05,
        diplomacy_weight=0.05,
        build_focus=["Warriors", "Barracks", "City Walls"],
        notes="defensive mobilization",
    ).normalized()

    decision = run_council_vote(
        default_ecosystem(),
        agenda_from_goal(goal),
        proposals_for_goal(goal, "war"),
    )
    handoffs = live_role_handoffs(decision)

    assert decision.agenda_domain == "war"
    assert decision.winner.proposal_id == "border_pressure"
    assert decision.winner.doctrine == "military"
    assert "military" in {row["recipient"] for row in handoffs}


class FixedStrategistLLM:
    def plan(self, _ctx):
        return GoalVector(
            expansion_weight=0.68,
            military_weight=0.1,
            tech_weight=0.12,
            diplomacy_weight=0.1,
            notes="test expansion intent",
        )


def test_live_strategist_replan_routes_goal_through_council():
    bb = TeamBlackboard()
    bb.begin_turn(0)
    role = StrategistRole(llm=FixedStrategistLLM(), replan_every=0)
    ctx = RoleContext(
        observation={},
        info={"turn": 0, "available_actions": {}},
        blackboard=bb,
        already_planned_actors=set(),
    )

    proposals = role.propose(ctx)

    assert proposals == []
    assert bb.council_trace
    latest = bb.council_trace[-1]
    assert latest["identity_id"] == "ada_compact"
    assert latest["agenda_domain"] == "expansion"
    assert "council:expansion/" in bb.goals.notes
    assert bb.goals.notes.startswith("executive_order:")
    assert bb.strategy_directive["council_decision"]["source"] == "council"
    assert bb.strategy_directive["council_decision"]["executor_handoffs"]
    assert all(
        row.get("order_text")
        for row in bb.strategy_directive["council_decision"]["executor_handoffs"]
    )
    assert bb.metrics["council.decision.expansion"] == 1.0
    assert any(
        row["kind"] == "handoff"
        and row["data"]["sender"] == "council"
        for row in bb.coordination_trace
    )
    assert bb.memory.get("council", "turn:0:decision:1")["winner"]


def test_civteam_act_trace_includes_live_council_routing():
    team = CivTeam(
        strategist_llm=FixedStrategistLLM(),
        strategist_replan_every=0,
    )

    action = team.act(
        {},
        {
            "turn": 0,
            "available_actions": {
                "unit": {100: {"move North": True}},
            },
        },
    )
    snapshot = team.snapshot()

    assert action == ("unit", 100, "move North")
    assert snapshot["council"][-1]["agenda_domain"] == "expansion"
    assert snapshot["trace"][-1]["council"]
    assert {
        packet["kind"]
        for packet in snapshot["handoff_ledger"]["packets"]
        if packet["sender"] == "council"
    } == {"macro_directive"}
