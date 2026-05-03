from civrealm.civ_team import CivTeam
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.coordinator import Coordinator
from civrealm.civ_team.llm.swarm_runtime import build_swarm_context
from civrealm.civ_team.roles.advisors import (
    AmbitionBrokerAdvisor,
    CartographerLogisticsAdvisor,
    CityHealthMonitorAdvisor,
    CityPlanAdvisor,
    DefenseAdvisor,
    EconomyPlanningAdvisor,
    HistorianArchivistAdvisor,
    IntelligenceDirectorAdvisor,
    MCTSRolloutPlannerAdvisor,
    PublicMoodAdvisor,
    ResearchAdvisor,
    SettlementAdvisor,
    StrategyTutorAdvisor,
    SuccessionCouncilAdvisor,
    TrainingDirectorAdvisor,
    TerritoryManagerAdvisor,
    VerificationAuditorAdvisor,
    WarGamesCouncilAdvisor,
)
from civrealm.civ_team.roles.base import RoleContext


def _ctx(info=None, observation=None, blackboard=None):
    return RoleContext(
        observation=observation or {},
        info=info or {"turn": 1, "my_player_id": 0},
        blackboard=blackboard or TeamBlackboard(civ_id=0),
        already_planned_actors=set(),
    )


def test_small_planner_agents_publish_distinct_reports_without_actions():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(5)
    bb.fronts = {"max_threat": 0.8, "defense_posture": "turtle"}
    info = {
        "turn": 5,
        "my_player_id": 0,
        "available_actions": {
            "unit": {100: {"build city": True, "move North": True}},
            "tech": {0: {"Bronze Working": True, "Pottery": True}},
        },
    }
    obs = {
        "city": {11: {"owner": 0, "size": 3}},
        "player": {0: {"player_id": 0, "tax": 50, "science": 50}},
    }

    proposals = Coordinator([
        SettlementAdvisor(),
        CartographerLogisticsAdvisor(),
        CityHealthMonitorAdvisor(),
        TerritoryManagerAdvisor(),
        DefenseAdvisor(),
        IntelligenceDirectorAdvisor(),
        VerificationAuditorAdvisor(),
        MCTSRolloutPlannerAdvisor(),
        WarGamesCouncilAdvisor(),
        HistorianArchivistAdvisor(),
        TrainingDirectorAdvisor(),
        ResearchAdvisor(),
        EconomyPlanningAdvisor(),
    ]).gather(obs, info, bb)

    assert proposals == []
    assert bb.subagent_reports["settlement_planner"]["report"]["settler_action_count"] == 1
    assert bb.subagent_reports["defense_planner"]["report"]["priority"] == "survive"
    assert bb.subagent_reports["cartographer_logistics"]["report"]["priority"]
    assert bb.subagent_reports["city_health_monitor"]["report"]["status"] in {"healthy", "watch", "critical"}
    assert bb.subagent_reports["territory_manager"]["report"]["work_orders"]
    assert "beliefs" in bb.subagent_reports["intelligence_director"]["report"]
    assert bb.subagent_reports["verification_auditor"]["report"]["status"] in {"pass", "warn"}
    assert bb.subagent_reports["mcts_rollout_planner"]["report"]["forecasts"]
    assert bb.subagent_reports["war_games_council"]["report"]["forecasts"]
    assert bb.subagent_reports["historian_archivist"]["report"]["doctrine_notes"]
    assert "weak_skills" in bb.subagent_reports["training_director"]["report"]
    assert bb.subagent_reports["research_planner"]["report"]["legal_count"] == 2
    assert bb.subagent_reports["economy_planner"]["report"]["posture"] in {"balanced", "research"}
    assert bb.metrics["subagent.report.settlement_planner"] == 1.0


def test_coordinator_deduplicates_advisor_reports_for_same_turn_and_input():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(5)
    info = {
        "turn": 5,
        "my_player_id": 0,
        "available_actions": {
            "unit": {100: {"build city": True, "move North": True}},
        },
    }
    obs = {"unit": {100: {"owner": 0, "unit_type": "Settlers"}}}
    coordinator = Coordinator([SettlementAdvisor()])

    coordinator.gather(obs, info, bb)
    coordinator.gather(obs, info, bb)

    assert bb.metrics["subagent.report.settlement_planner"] == 1.0
    assert bb.metrics["advisor.cache_hit.settlement_planner"] == 1.0


def test_city_advisors_explain_size_one_growth_blocker():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(
        expansion_weight=0.55,
        military_weight=0.10,
        tech_weight=0.20,
        diplomacy_weight=0.15,
    )
    ctx = _ctx(
        info={
            "turn": 2,
            "my_player_id": 0,
            "available_actions": {
                "city": {
                    11: {
                        "produce Settlers": True,
                        "produce Barracks": True,
                        "produce Coinage": True,
                    }
                }
            },
        },
        observation={"city": {11: {"owner": 0, "size": 1, "food_surplus": 2}}},
        blackboard=bb,
    )

    CityHealthMonitorAdvisor().report(ctx)
    CityPlanAdvisor().report(ctx)

    health = bb.city_health_plan
    assert health["status"] == "watch"
    assert health["growth_blocker_count"] == 1
    assert health["city_reports"][0]["growth_block_reason"] == "size_1_population_cost"
    assert "grow_to_size_two_before_population_cost_output" in health["city_reports"][0]["recommended_options"]

    plan = bb.city_plans[11]
    assert plan["focus"] == "growth_incubation"
    assert "coinage" not in plan["keywords"]
    assert "barracks" not in plan["keywords"]
    assert set(plan["keywords"]) == {"growth", "food", "low commitment"}
    assert "size-one city" in plan["reason"]


def test_city_plan_keeps_fourth_city_settler_pressure_until_target_floor():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(
        expansion_weight=0.55,
        military_weight=0.10,
        tech_weight=0.20,
        diplomacy_weight=0.15,
    )
    bb.environment_frame = {
        "facts": {"cities": 3, "target_city_floor": 4},
        "pressures": {"expansion": 0.70},
    }
    ctx = _ctx(
        info={
            "turn": 18,
            "my_player_id": 0,
            "available_actions": {
                "city": {
                    136: {
                        "produce Settlers": True,
                        "produce Barracks": True,
                        "produce Coinage": True,
                    }
                }
            },
        },
        observation={
            "city": {
                121: {"owner": 0, "size": 1},
                126: {"owner": 0, "size": 1},
                136: {"owner": 0, "size": 1},
            }
        },
        blackboard=bb,
    )

    SettlementAdvisor().report(ctx)
    CityPlanAdvisor().report(ctx)

    settlement = bb.subagent_reports["settlement_planner"]["report"]
    assert settlement["target_cities"] == 4
    assert settlement["posture"] == "produce_settlers"
    plan = bb.city_plans[136]
    assert plan["focus"] == "fourth_city_timing"
    assert "settlers" in plan["keywords"]
    assert "target city floor unmet" in plan["reason"]


def test_settlement_advisor_keeps_production_pressure_when_pending_city_is_not_enough():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(
        expansion_weight=0.60,
        military_weight=0.10,
        tech_weight=0.20,
        diplomacy_weight=0.10,
    )
    bb.environment_frame = {
        "facts": {"cities": 2, "target_city_floor": 4},
        "pressures": {"expansion": 0.75},
    }
    ctx = _ctx(
        info={
            "turn": 14,
            "my_player_id": 0,
            "available_actions": {
                "unit": {132: {"build city": True}},
                "city": {121: {"produce Settlers": True}},
            },
        },
        observation={
            "city": {
                121: {"owner": 0, "size": 1},
                126: {"owner": 0, "size": 1},
            }
        },
        blackboard=bb,
    )

    SettlementAdvisor().report(ctx)
    CityPlanAdvisor().report(ctx)

    settlement = bb.subagent_reports["settlement_planner"]["report"]
    assert settlement["posture"] == "execute_and_produce_settlers"
    assert settlement["projected_city_count"] == 3
    assert "settlers" in settlement["build_keywords"]
    assert bb.city_plans[121]["focus"] == "fourth_city_timing"


def test_verification_auditor_flags_missed_early_expansion_checkpoint():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(
        expansion_weight=0.55,
        military_weight=0.10,
        tech_weight=0.20,
        diplomacy_weight=0.15,
    )
    ctx = _ctx(
        info={"turn": 20, "my_player_id": 0},
        observation={
            "city": {
                121: {"owner": 0, "size": 1},
                126: {"owner": 0, "size": 1},
            }
        },
        blackboard=bb,
    )

    report = VerificationAuditorAdvisor().report(ctx)

    assert report["status"] == "warn"
    assert report["checks"]["early_expansion_missed"] is True
    assert report["checks"]["growth_stalled"] is True
    assert bb.metrics["advisor.verification_auditor.escalation"] == 1.0
    assert bb.latent_requests[-1]["sender"] == "verification_auditor"


def test_large_swarm_agent_invokes_specific_subagents_and_reads_reports():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(7)
    bb.fronts = {"max_threat": 0.6, "defense_posture": "deter"}
    ctx = _ctx(
        info={
            "turn": 7,
            "my_player_id": 0,
            "available_actions": {
                "city": {11: {"produce Settlers": True}},
                "tech": {0: {"Currency": True}},
            },
        },
        observation={"city": {11: {"owner": 0, "size": 3}}},
        blackboard=bb,
    )

    context = build_swarm_context(ctx, "strategist")

    assert set(context["available_subagents"]) == {
        "settlement_planner",
        "cartographer_logistics",
        "territory_manager",
        "city_health_monitor",
        "mechanics_tutor",
        "strategy_tutor",
        "public_mood",
        "ambition_broker",
        "succession_council",
        "intelligence_director",
        "verification_auditor",
        "mcts_rollout_planner",
        "war_games_council",
        "historian_archivist",
        "training_director",
        "defense_planner",
        "research_planner",
        "economy_planner",
    }
    assert set(context["subagents"]).issubset(set(context["available_subagents"]))
    assert context["subagents"]
    assert len(context["subagents"]) <= 2
    assert context["delegation_plan"]["mode"] == "delegate"
    assert "subagent_reports" in context["tools"]
    for name in context["subagents"]:
        assert context["tools"]["subagent_reports"][name]["caller"] == "strategist"
        assert bb.metrics[f"subagent.call.strategist.{name}"] == 1.0
    assert any(row["caller"] == "strategist" for row in bb.handoff_trace)


def test_society_advisors_publish_distinct_state_and_upward_requests():
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(24)
    bb.fronts = {"max_threat": 0.72, "defense_posture": "turtle"}
    info = {
        "turn": 24,
        "my_player_id": 0,
        "available_actions": {
            "city": {11: {"produce Settlers": True}},
            "unit": {7: {"move North": True}},
        },
    }
    obs = {"city": {11: {"owner": 0, "size": 2}}}

    proposals = Coordinator([
        PublicMoodAdvisor(),
        AmbitionBrokerAdvisor(),
        SuccessionCouncilAdvisor(),
        StrategyTutorAdvisor(),
    ]).gather(obs, info, bb)

    assert proposals == []
    assert bb.subagent_reports["public_mood"]["report"]["mood"] in {
        "restless",
        "watchful",
        "confident",
    }
    assert "ambitious_holders" in bb.subagent_reports["ambition_broker"]["report"]
    assert "regime_continuity" in bb.subagent_reports["succession_council"]["report"]
    assert bb.subagent_reports["strategy_tutor"]["report"]["doctrine_questions"]
    assert any(
        request["sender"] in {"public_mood", "strategy_tutor", "ambition_broker", "succession_council"}
        for request in bb.latent_requests
    )


def test_civteam_snapshot_exposes_named_subagent_reports_and_handoffs():
    info = {
        "turn": 1,
        "my_player_id": 0,
        "available_actions": {
            "city": {
                11: {
                    "produce Settlers": True,
                    "produce Granary": True,
                }
            }
        },
    }
    obs = {"city": {11: {"owner": 0, "size": 3}}}

    team = CivTeam(civ_id=0)
    team.act(obs, info)
    snap = team.snapshot()

    assert "settlement_planner" in snap["subagent_reports"]
    assert "city_health_monitor" in snap["subagent_reports"]
    assert "territory_manager" in snap["subagent_reports"]
    assert snap["subagent_reports"]["city_plan"]["report"]["city_count"] == 1
    assert snap["handoffs"]
