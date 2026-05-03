from civrealm.civ_team import CivTeam
from civrealm.civ_team.architecture.information_flow import summarize_information_flow
from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.foreign_relations import ForeignRelation
from civrealm.civ_team.llm.swarm_runtime import build_swarm_context
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.roles.strategist import StrategistRole
from civrealm.civ_team.strategy.early_game import (
    EarlyGameState,
    OpeningEvolutionStore,
    apply_opening_to_goal,
    early_game_context,
    opening_blend_for_goal,
    select_opening,
)


def _ctx(info=None, observation=None, blackboard=None):
    return RoleContext(
        observation=observation or {},
        info=info or {"turn": 1},
        blackboard=blackboard or TeamBlackboard(civ_id=0),
        already_planned_actors=set(),
    )


def _bootstrap_state(**overrides):
    data = {
        "turn": 2,
        "cities": 1,
        "units": 2,
        "enemy_units": 0,
        "enemy_cities": 0,
        "visible_players": 0,
        "max_threat": 0.0,
        "mean_trust": 0.5,
        "has_settler_action": True,
        "has_worker_action": False,
        "has_city_production": True,
        "current_gold": 0.0,
    }
    data.update(overrides)
    return EarlyGameState(**data)


def test_opening_selector_prefers_rapid_expansion_for_safe_bootstrap():
    plan, scores = select_opening(_bootstrap_state())

    assert plan.name == "rapid_expansion"
    assert scores["rapid_expansion"] > scores["safe_expansion"]


def test_opening_selector_switches_to_defense_under_contact_threat():
    plan, scores = select_opening(
        _bootstrap_state(
            turn=8,
            enemy_units=4,
            visible_players=1,
            max_threat=0.8,
        )
    )

    assert plan.name == "defensive_contact"
    assert scores["defensive_contact"] > scores["rapid_expansion"]


def test_opening_evolution_can_bias_future_openings_without_training():
    store = OpeningEvolutionStore()
    store.record("science_economy", 10.0)

    plan, _scores = select_opening(
        _bootstrap_state(cities=2, has_settler_action=False, has_worker_action=True),
        evolution=store,
    )

    assert plan.name == "science_economy"
    assert store.snapshot()["science_economy"]["plays"] == 1


def test_opening_blends_into_goal_vector_for_tensor_roles():
    plan, _scores = select_opening(_bootstrap_state())
    goal = apply_opening_to_goal(
        GoalVector(expansion_weight=0.25, military_weight=0.25, tech_weight=0.25, diplomacy_weight=0.25),
        plan,
        _bootstrap_state(),
    )

    assert goal.expansion_weight > goal.military_weight
    assert "Settlers" in goal.build_focus
    assert "opening=rapid_expansion" in goal.notes


def test_opening_blend_preserves_strong_military_intent_during_bootstrap():
    state = _bootstrap_state(turn=2, cities=1)
    plan, _scores = select_opening(state)
    llm_goal = GoalVector(
        expansion_weight=0.05,
        military_weight=0.85,
        tech_weight=0.05,
        diplomacy_weight=0.05,
    )

    blend = opening_blend_for_goal(llm_goal, plan, state)
    grounded = apply_opening_to_goal(llm_goal, plan, state, blend=blend)

    assert blend == 0.30
    assert grounded.military_weight > grounded.expansion_weight


def test_opening_blend_preserves_strong_llm_intent_after_bootstrap():
    state = _bootstrap_state(
        turn=12,
        cities=2,
        units=4,
        visible_players=1,
        max_threat=0.25,
        has_settler_action=False,
    )
    plan, _scores = select_opening(state)
    llm_goal = GoalVector(
        expansion_weight=0.05,
        military_weight=0.85,
        tech_weight=0.05,
        diplomacy_weight=0.05,
    )

    blend = opening_blend_for_goal(llm_goal, plan, state)
    grounded = apply_opening_to_goal(llm_goal, plan, state, blend=blend)

    assert blend < 0.5
    assert grounded.military_weight > grounded.expansion_weight
    assert "blend=0." in grounded.notes


def test_swarm_strategist_gets_grounded_early_game_tool_context():
    bb = TeamBlackboard(civ_id=0)
    context = build_swarm_context(
        _ctx(
            info={
                "turn": 1,
                "my_player_id": 0,
                "available_actions": {
                    "city": {11: {"produce Settlers": True}},
                    "unit": {7: {"build city": True}},
                },
            },
            observation={"city": {11: {"owner": 0, "size": 3}}},
            blackboard=bb,
        ),
        "strategist",
        requested_tools=["early_game_plan"],
    )

    opening = context["tools"]["early_game_plan"]["selected_opening"]
    assert opening["name"] == "rapid_expansion"
    assert bb.opening_plan["selected_opening"]["name"] == "rapid_expansion"
    assert bb.metrics["swarm.tool.early_game_plan"] == 1.0


def test_heuristic_strategist_records_shared_opening_plan():
    bb = TeamBlackboard(civ_id=0)
    role = StrategistRole(replan_every=1)

    role.propose(
        _ctx(
            info={
                "turn": 1,
                "my_player_id": 0,
                "available_actions": {"city": {11: {"produce Settlers": True}}},
            },
            observation={"city": {11: {"owner": 0, "size": 3}}},
            blackboard=bb,
        )
    )

    assert bb.goals.expansion_weight > bb.goals.military_weight
    assert bb.opening_plan["selected_opening"]["name"] == "rapid_expansion"
    assert bb.metrics["early_game.opening.rapid_expansion"] == 1.0
    assert "early_game" in bb.memory.namespace_owners


def test_civteam_trace_proves_opening_reaches_env_facing_decision():
    team = CivTeam(civ_id=0)
    info = {
        "turn": 1,
        "my_player_id": 0,
        "available_actions": {
            "city": {
                11: {
                    "produce Settlers": True,
                    "produce Granary": True,
                }
            },
            "unit": {
                7: {
                    "build city": True,
                    "move north": True,
                }
            },
        },
    }
    obs = {
        "city": {11: {"owner": 0, "size": 3}},
        "unit": {7: {"owner": 0, "type_name": "Settlers"}},
    }

    action = team.act(obs, info)
    snap = team.snapshot()
    flow = summarize_information_flow(snap["trace"])

    assert action is not None
    assert snap["opening_plan"]["selected_opening"]["name"] == "rapid_expansion"
    assert snap["trace"][-1]["opening_plan"]["selected_opening"]["name"] == "rapid_expansion"
    assert flow["counts"]["channels"]["brain.opening"] >= 1


def test_civteam_reward_observation_records_opening_outcome():
    team = CivTeam(civ_id=0)
    info = {
        "turn": 1,
        "my_player_id": 0,
        "available_actions": {
            "city": {11: {"produce Settlers": True}},
        },
    }
    obs = {"city": {11: {"owner": 0, "size": 3}}}

    team.act(obs, info)
    team.observe_reward(2.0, {"turn": 2})

    outcomes = team.blackboard.memory.query(namespace="early_game.outcomes")
    assert outcomes[-1].value == {"opening": "rapid_expansion", "reward": 2.0}


def test_early_game_context_responds_to_foreign_relation_threat():
    bb = TeamBlackboard(civ_id=0)
    bb.foreign_relations = {
        2: ForeignRelation(player_id=2, threat=0.8, trust=0.2, stance="hostile")
    }

    context = early_game_context(
        {
            "turn": 6,
            "my_player_id": 0,
            "available_actions": {"city": {11: {"produce Warriors": True}}},
        },
        {
            "city": {11: {"owner": 0}},
            "unit": {7: {"owner": 0}},
            "others_unit": {99: {"owner": 2}, 100: {"owner": 2}},
            "others_player": {2: {"player_id": 2}},
        },
        bb,
    )

    assert context["selected_opening"]["name"] == "defensive_contact"
    assert context["state"]["phase"] == "defensive_contact"
