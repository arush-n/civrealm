from civrealm.civ_team import CivTeam
from civrealm.civ_team.architecture.information_flow import summarize_information_flow
from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.foreign_relations import ForeignRelation
from civrealm.civ_team.llm.swarm_runtime import build_swarm_context
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.roles.strategist import StrategistRole
from civrealm.civ_team.strategy.emergent import (
    StrategyEvolutionStore,
    emergent_strategy_context,
    select_strategy_directive,
)
from civrealm.civ_team.strategy.decision_context import build_decision_context
from civrealm.civ_team.strategy.environment_explainer import explain_environment


def _ctx(info=None, observation=None, blackboard=None):
    return RoleContext(
        observation=observation or {},
        info=info or {"turn": 1},
        blackboard=blackboard or TeamBlackboard(civ_id=0),
        already_planned_actors=set(),
    )


def _founding_info():
    return {
        "turn": 1,
        "my_player_id": 0,
        "available_actions": {
            "city": {11: {"produce Settlers": True, "produce Warriors": True}},
            "unit": {7: {"build city": True, "build road": True}},
            "tech": {"cur_player": {"research Pottery": True}},
        },
    }


def _founding_obs():
    return {
        "city": {11: {"owner": 0, "size": 3}},
        "unit": {7: {"owner": 0, "type_name": "Settlers"}},
        "player": {0: {"gold": 50}},
    }


def test_environment_explainer_creates_compact_role_frame():
    bb = TeamBlackboard(civ_id=0)
    frame = explain_environment(_founding_info(), _founding_obs(), bb)

    assert frame["phase"] == "founding"
    assert frame["pressures"]["expansion"] > 0.3
    assert frame["affordances"]["can_found_city"] is True
    assert "engineer" in frame["agent_focus"]
    assert bb.environment_frame["summary"] == frame["summary"]
    assert bb.metrics["memory.write.environment_frame"] == 1.0


def test_environment_explainer_keeps_expansion_pressure_until_goal_city_floor():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(
        expansion_weight=0.62,
        military_weight=0.12,
        tech_weight=0.16,
        diplomacy_weight=0.10,
        build_focus=["Settlers", "Workers"],
    )
    info = {
        "turn": 18,
        "my_player_id": 0,
        "available_actions": {
            "city": {11: {"produce Settlers": True, "produce Warriors": True}},
            "unit": {7: {"move NorthWest": True, "plant": True}},
        },
    }
    obs = {
        "city": {
            11: {"owner": 0, "size": 3},
            12: {"owner": 0, "size": 2},
            13: {"owner": 0, "size": 1},
        },
        "unit": {7: {"owner": 0, "type_name": "Settlers"}},
    }

    frame = explain_environment(info, obs, bb)

    assert frame["facts"]["target_city_floor"] == 4
    assert frame["phase"] == "expansion_race"
    assert frame["pressures"]["expansion"] >= 0.35
    assert "queue_fourth_settler_before_wonder" in frame["tensor_directives"]["governor"]
    assert "settle_fourth_city" in frame["tensor_directives"]["engineer"]


def test_emergent_strategy_switches_to_border_security_under_threat():
    bb = TeamBlackboard(civ_id=0)
    bb.foreign_relations = {
        2: ForeignRelation(player_id=2, threat=0.85, trust=0.2, stance="hostile")
    }
    info = _founding_info()
    obs = _founding_obs() | {
        "others_unit": {
            99: {"owner": 2},
            100: {"owner": 2},
            101: {"owner": 2},
        },
        "others_player": {2: {"player_id": 2}},
    }

    context = emergent_strategy_context(info, obs, bb)

    assert context["environment"]["phase"] == "crisis_defense"
    assert context["selected_directive"]["name"] == "secure_borders"
    assert bb.strategy_directive["selected_directive"]["name"] == "secure_borders"


def test_strategy_evolution_memory_can_override_contextual_default():
    bb = TeamBlackboard(civ_id=0)
    frame = explain_environment(_founding_info(), _founding_obs(), bb)
    store = StrategyEvolutionStore()
    store.record("compound_science", 30.0)

    directive, scores = select_strategy_directive(frame, evolution=store)

    assert directive.name == "compound_science"
    assert scores["compound_science"] > scores["expand_and_connect"]


def test_swarm_strategist_gets_environment_and_strategy_tools():
    bb = TeamBlackboard(civ_id=0)
    context = build_swarm_context(
        _ctx(info=_founding_info(), observation=_founding_obs(), blackboard=bb),
        "strategist",
        requested_tools=["environment_frame", "strategy_directive"],
    )

    assert context["tools"]["environment_frame"]["phase"] == "founding"
    assert context["tools"]["strategy_directive"]["selected_directive"]["name"]
    assert bb.metrics["swarm.tool.environment_frame"] == 1.0
    assert bb.metrics["swarm.tool.strategy_directive"] == 1.0


def test_decision_context_routes_llm_thinking_to_tensor_roles():
    bb = TeamBlackboard(civ_id=0)
    bb.write_memory(
        "strategy.outcomes",
        "turn:0",
        {"summary": "rapid expansion produced the first city"},
        "strategy",
        tags=["strategy"],
    )

    context = build_decision_context(
        _ctx(info=_founding_info(), observation=_founding_obs(), blackboard=bb),
        "strategist",
    )

    assert "settlement" in context["tensor_routing"]["engineer"]["expected_action_categories"]
    assert context["call_plan"][0]["agent"] == "settlement_planner"
    assert context["memory_cues"]
    assert "build_city" in " ".join(context["checks"])
    assert bb.metrics["infoflow.publish.brain.decision_context"] == 1.0


def test_contextualized_strategist_writes_directive_into_goal_notes():
    bb = TeamBlackboard(civ_id=0)

    StrategistRole(replan_every=1).propose(
        _ctx(info=_founding_info(), observation=_founding_obs(), blackboard=bb)
    )

    assert bb.strategy_directive["selected_directive"]["name"] == "expand_and_connect"
    assert bb.environment_frame["phase"] == "founding"
    assert "directive=expand_and_connect" in bb.goals.notes


def test_civteam_trace_proves_environment_and_directive_reach_actions():
    team = CivTeam(civ_id=0)
    action = team.act(_founding_obs(), _founding_info())
    snap = team.snapshot()
    flow = summarize_information_flow(snap["trace"])

    assert action is not None
    assert snap["trace"][-1]["environment_frame"]["phase"] == "founding"
    assert snap["trace"][-1]["strategy_directive"]["selected_directive"]["name"]
    assert flow["counts"]["channels"]["env.explanation"] >= 1
    assert flow["counts"]["channels"]["brain.directive"] >= 1


def test_reward_observation_records_llm_side_strategy_outcome():
    team = CivTeam(civ_id=0)

    team.act(_founding_obs(), _founding_info())
    team.observe_reward(3.0, {"turn": 2})

    records = team.blackboard.memory.query(namespace="strategy.outcomes")
    assert records
    assert records[0].value["strategy"] == "expand_and_connect"
    assert records[0].value["reward"] == 3.0
