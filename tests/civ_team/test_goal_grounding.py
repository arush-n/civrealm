from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.foreign_relations import ForeignRelation
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.roles.strategist import StrategistRole
from civrealm.civ_team.strategy.goal_grounding import ground_goal_for_gameplay


def _ctx(info=None, observation=None, blackboard=None):
    return RoleContext(
        observation=observation or {},
        info=info or {"turn": 1, "my_player_id": 0},
        blackboard=blackboard or TeamBlackboard(civ_id=0),
        already_planned_actors=set(),
    )


def test_goal_grounding_converts_abstract_llm_goal_into_early_expansion_command():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(1)
    goal = GoalVector(
        expansion_weight=0.05,
        military_weight=0.05,
        tech_weight=0.10,
        diplomacy_weight=0.80,
        tech_focus=["legal_treaty", "peacekeeping"],
        build_focus=["territory", "trade"],
        notes="abstract treaty plan",
    )
    grounded = ground_goal_for_gameplay(
        goal,
        _ctx(
            info={
                "turn": 1,
                "my_player_id": 0,
                "available_actions": {
                    "unit": {7: {"build city": True}},
                    "city": {11: {"produce Settlers": True}},
                },
            },
            observation={"unit": {7: {"owner": 0}}},
            blackboard=bb,
        ),
    )

    assert grounded.expansion_weight > grounded.diplomacy_weight
    assert grounded.diplomacy_weight <= 0.25
    assert grounded.tech_focus == ["Pottery", "The Wheel", "Currency"]
    assert grounded.build_focus == ["Settlers", "Workers", "Granary"]
    assert "grounded=" in grounded.notes
    assert bb.metrics["goal_grounding.adjusted"] == 1.0


def test_goal_grounding_switches_to_defense_under_visible_threat():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(6)
    bb.foreign_relations = {
        2: ForeignRelation(player_id=2, threat=0.9, trust=0.1, stance="hostile")
    }
    grounded = ground_goal_for_gameplay(
        GoalVector(
            expansion_weight=0.80,
            military_weight=0.05,
            tech_weight=0.10,
            diplomacy_weight=0.05,
            build_focus=["Settlers"],
            tech_focus=["Currency"],
        ),
        _ctx(
            info={
                "turn": 6,
                "my_player_id": 0,
                "available_actions": {"city": {11: {"produce Warriors": True}}},
            },
            observation={
                "city": {11: {"owner": 0}},
                "unit": {7: {"owner": 0}},
                "others_unit": {99: {"owner": 2}, 100: {"owner": 2}},
            },
            blackboard=bb,
        ),
    )

    assert grounded.military_weight > grounded.expansion_weight
    assert "Warriors" in grounded.build_focus
    assert bb.metrics["goal_grounding.threat_prioritizes_defense"] == 1.0


def test_strategist_applies_grounding_to_llm_output_before_blackboard_write():
    class AbstractLLM:
        def plan(self, _ctx):
            return GoalVector(
                expansion_weight=0.05,
                military_weight=0.05,
                tech_weight=0.10,
                diplomacy_weight=0.80,
                tech_focus=["legal_treaty"],
                build_focus=["territory"],
                notes="small model drift",
            )

    bb = TeamBlackboard(civ_id=0)
    role = StrategistRole(llm=AbstractLLM(), replan_every=0)

    role.propose(
        _ctx(
            info={
                "turn": 1,
                "my_player_id": 0,
                "available_actions": {
                    "unit": {7: {"build city": True}},
                    "city": {11: {"produce Settlers": True}},
                },
            },
            observation={"unit": {7: {"owner": 0}}},
            blackboard=bb,
        )
    )

    assert bb.goals.expansion_weight > bb.goals.diplomacy_weight
    assert "Settlers" in bb.goals.build_focus
    assert "legal_treaty" not in bb.goals.tech_focus
    assert bb.metrics["goal_source.llm"] == 1.0
    assert bb.metrics["goal_grounding.adjusted"] >= 1.0
