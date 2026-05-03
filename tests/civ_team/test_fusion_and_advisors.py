from civrealm.civ_team import CivTeam
from civrealm.civ_team.arbiter import Arbiter, Proposal
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.coordinator import Coordinator
from civrealm.civ_team.foreign_relations import ForeignRelation
from civrealm.civ_team.fusion import ProposalFusionScorer
from civrealm.civ_team.interaction import DecisionSource
from civrealm.civ_team.architecture.ownership import (
    annotate_proposal_ownership,
    validate_proposal_ownership,
)
from civrealm.civ_team.roles.advisors import (
    CartographerLogisticsAdvisor,
    CityPlanAdvisor,
    InteractionBudgetAdvisor,
    ThreatMapAdvisor,
    TerritoryManagerAdvisor,
)


def test_fusion_prefers_grounded_deescalation_over_unsafe_concession():
    bb = TeamBlackboard(civ_id=0)
    bb.goals.diplomacy_weight = 0.65
    bb.goals.military_weight = 0.20
    bb.fronts = {"max_threat": 0.85}

    unsafe = Proposal(
        role_name="diplomat",
        ctrl_type="dipl",
        actor_id=2,
        action_name="add_clause_ShareMap_2_0_1",
        score=0.9,
        urgency=0.1,
        extra={
            "source": DecisionSource.LLM,
            "target_player": 2,
            "target_threat": 0.9,
            "target_trust": 0.2,
            "diplomacy_kind": "concession",
        },
    )
    safe = Proposal(
        role_name="diplomat",
        ctrl_type="dipl",
        actor_id=2,
        action_name="add_clause_Peace_2_0_1",
        score=0.7,
        urgency=0.1,
        extra={
            "source": DecisionSource.HEURISTIC,
            "target_player": 2,
            "target_threat": 0.9,
            "target_trust": 0.2,
            "diplomacy_kind": "deescalation",
        },
    )

    scorer = ProposalFusionScorer()
    unsafe_score, unsafe_parts = scorer.score(unsafe, bb)
    safe_score, safe_parts = scorer.score(safe, bb)

    assert safe_score > unsafe_score
    assert safe_parts["tags"]["safety_mode"] == "diplomatic_deescalation"
    assert unsafe_parts["tags"]["safety_mode"] == "unsafe_unreciprocated_diplomacy"


def test_advisors_write_shared_blackboard_state_for_roles_and_arbiter():
    bb = TeamBlackboard(civ_id=0)
    bb.foreign_relations = {
        2: ForeignRelation(
            player_id=2,
            diplomatic_state="war",
            threat=0.82,
            trust=0.2,
            stance="hostile",
        )
    }
    info = {
        "turn": 3,
        "my_player_id": 0,
        "available_actions": {
            "city": {
                11: {
                    "produce City Walls": True,
                    "produce Settlers": True,
                }
            }
        },
    }
    obs = {"city": {11: {"owner": 0, "size": 3}}}

    Coordinator([
        ThreatMapAdvisor(),
        CityPlanAdvisor(),
        InteractionBudgetAdvisor(),
    ]).gather(obs, info, bb)

    assert bb.fronts["primary_rival"] == 2
    assert bb.fronts["defense_posture"] == "turtle"
    assert bb.city_plans[11]["focus"] == "defense"
    assert bb.strategic_flags["need_defense"] is True
    assert bb.metrics["advisor.threat_map"] == 1.0


def test_interaction_budget_publishes_expansion_action_economy_plan():
    bb = TeamBlackboard(civ_id=0)
    bb.goals.expansion_weight = 0.70
    bb.goals.military_weight = 0.10
    bb.goals.tech_weight = 0.10
    bb.goals.diplomacy_weight = 0.10
    bb.environment_frame = {
        "facts": {"cities": 3, "target_city_floor": 4},
        "pressures": {"expansion": 0.75},
        "affordances": {"can_choose_production": False},
    }
    bb.territory_plan = {
        "city_count": 3,
        "posture": "create_settler_surface",
    }
    info = {
        "turn": 18,
        "my_player_id": 0,
        "available_actions": {
            "unit": {
                106: {"cultivate": True},
                108: {"move North": True},
            },
        },
    }
    obs = {
        "city": {
            121: {"owner": 0},
            126: {"owner": 0},
            135: {"owner": 0},
        }
    }

    Coordinator([InteractionBudgetAdvisor()]).gather(obs, info, bb)

    plan = bb.action_economy_plan
    assert plan["mode"] == "expansion_output_bottleneck"
    assert plan["unit_micro_budget"] == 0
    assert "worker_infrastructure_executor" not in plan["defer_engineer_tensor_agents"]
    assert "recon_executor" in plan["defer_engineer_tensor_agents"]
    assert "settlement_executor" in plan["exempt_engineer_tensor_agents"]
    assert plan["evidence"]["city_output_queue_wait"] is True
    assert plan["evidence"]["live_city_output_surface"] is False
    assert bb.strategic_flags["action_economy_mode"] == "expansion_output_bottleneck"
    assert bb.subagent_reports["interaction_budget"]["report"]["action_economy_plan"] == plan


def test_interaction_budget_defers_worker_when_live_city_output_exists():
    bb = TeamBlackboard(civ_id=0)
    bb.goals.expansion_weight = 0.70
    bb.goals.military_weight = 0.10
    bb.goals.tech_weight = 0.10
    bb.goals.diplomacy_weight = 0.10
    bb.environment_frame = {
        "facts": {"cities": 3, "target_city_floor": 4},
        "pressures": {"expansion": 0.75},
        "affordances": {"can_choose_production": True},
    }
    bb.territory_plan = {
        "city_count": 3,
        "posture": "create_settler_surface",
    }
    info = {
        "turn": 18,
        "my_player_id": 0,
        "available_actions": {
            "unit": {
                106: {"cultivate": True},
            },
            "city": {
                135: {"produce Settlers": True},
            },
        },
    }
    obs = {
        "city": {
            121: {"owner": 0},
            126: {"owner": 0},
            135: {"owner": 0},
        }
    }

    Coordinator([InteractionBudgetAdvisor()]).gather(obs, info, bb)

    plan = bb.action_economy_plan
    assert plan["mode"] == "expansion_output_bottleneck"
    assert "worker_infrastructure_executor" in plan["defer_engineer_tensor_agents"]
    assert plan["evidence"]["city_output_queue_wait"] is False
    assert plan["evidence"]["live_city_output_surface"] is True


def test_interaction_budget_treats_buy_as_live_city_output():
    bb = TeamBlackboard(civ_id=0)
    bb.goals.expansion_weight = 0.70
    bb.goals.military_weight = 0.10
    bb.goals.tech_weight = 0.10
    bb.goals.diplomacy_weight = 0.10
    bb.environment_frame = {
        "facts": {"cities": 3, "target_city_floor": 4},
        "pressures": {"expansion": 0.75},
        "affordances": {"can_choose_production": False},
    }
    bb.territory_plan = {
        "city_count": 3,
        "posture": "create_settler_surface",
    }
    info = {
        "turn": 42,
        "my_player_id": 0,
        "available_actions": {
            "unit": {
                106: {"cultivate": True},
            },
            "city": {
                143: {"city buy production": True},
            },
        },
    }
    obs = {
        "city": {
            121: {"owner": 0},
            126: {"owner": 0},
            143: {"owner": 0},
        }
    }

    Coordinator([InteractionBudgetAdvisor()]).gather(obs, info, bb)

    plan = bb.action_economy_plan
    assert plan["mode"] == "expansion_output_bottleneck"
    assert "worker_infrastructure_executor" in plan["defer_engineer_tensor_agents"]
    assert plan["evidence"]["city_buy_action_count"] == 1
    assert plan["evidence"]["city_output_action_count"] == 1
    assert plan["evidence"]["city_output_queue_wait"] is False
    assert plan["evidence"]["live_city_output_surface"] is True


def test_interaction_budget_does_not_defer_extracted_replay_slices():
    bb = TeamBlackboard(civ_id=0)
    bb.goals.expansion_weight = 0.70
    bb.environment_frame = {
        "facts": {"cities": 3, "target_city_floor": 4},
        "pressures": {"expansion": 0.75},
    }
    bb.territory_plan = {"city_count": 3, "posture": "create_settler_surface"}
    info = {
        "turn": 18,
        "my_player_id": 0,
        "extracted_freeciv": {"role": "engineer"},
        "available_actions": {
            "unit": {
                106: {"cultivate": True},
            },
        },
    }

    Coordinator([InteractionBudgetAdvisor()]).gather({}, info, bb)

    assert bb.action_economy_plan["mode"] == "normal"
    assert bb.action_economy_plan["unit_micro_budget"] == 99
    assert bb.action_economy_plan["evidence"]["extracted_freeciv"] is True


def test_interaction_budget_does_not_infer_bottleneck_from_missing_city_state():
    bb = TeamBlackboard(civ_id=0)
    bb.goals.expansion_weight = 0.70
    info = {
        "turn": 1,
        "my_player_id": 0,
        "available_actions": {
            "unit": {
                116: {"move North": True, "move East": True},
            },
        },
    }
    obs = {"unit": {116: {"owner": 0, "type_rule_name": "Explorer"}}}

    Coordinator([InteractionBudgetAdvisor()]).gather(obs, info, bb)

    assert bb.action_economy_plan["mode"] == "normal"
    assert bb.action_economy_plan["unit_micro_budget"] == 99


def test_territory_manager_uses_target_city_floor_beyond_three_cities():
    bb = TeamBlackboard(civ_id=0)
    bb.goals.expansion_weight = 0.70
    bb.environment_frame = {
        "facts": {"cities": 3, "target_city_floor": 4},
        "pressures": {"expansion": 0.75},
    }
    info = {
        "turn": 19,
        "my_player_id": 0,
        "available_actions": {
            "unit": {
                108: {"move North": True},
            },
        },
    }
    obs = {
        "city": {
            121: {"owner": 0},
            126: {"owner": 0},
            136: {"owner": 0},
        }
    }

    Coordinator([TerritoryManagerAdvisor()]).gather(obs, info, bb)

    assert bb.territory_plan["target_city_floor"] == 4
    assert bb.territory_plan["posture"] == "create_settler_surface"
    assert any(
        order["order"] == "ask_governor_for_settler_worker_output"
        for order in bb.territory_plan["work_orders"]
    )


def test_cartographer_keeps_route_settler_priority_until_target_floor():
    bb = TeamBlackboard(civ_id=0)
    bb.goals.expansion_weight = 0.70
    bb.environment_frame = {
        "facts": {"cities": 3, "target_city_floor": 4},
        "pressures": {"expansion": 0.75},
    }
    info = {
        "turn": 19,
        "my_player_id": 0,
        "available_actions": {
            "unit": {
                108: {"move North": True},
            },
        },
    }
    obs = {
        "city": {
            121: {"owner": 0},
            126: {"owner": 0},
            136: {"owner": 0},
        }
    }

    Coordinator([CartographerLogisticsAdvisor()]).gather(obs, info, bb)

    assert bb.logistics_plan["target_city_floor"] == 4
    assert bb.logistics_plan["priority"] == "produce_or_route_settlers"
    assert any(
        request.get("request_type") == "logistics_gap"
        and request.get("subject", {}).get("target_city_floor") == 4
        for request in bb.latent_requests
    )


def test_cartographer_keeps_production_priority_when_pending_settlement_still_misses_floor():
    bb = TeamBlackboard(civ_id=0)
    bb.goals.expansion_weight = 0.70
    bb.environment_frame = {
        "facts": {"cities": 2, "target_city_floor": 4},
        "pressures": {"expansion": 0.75},
    }
    info = {
        "turn": 14,
        "my_player_id": 0,
        "available_actions": {
            "unit": {
                132: {"build city": True},
            },
        },
    }
    obs = {
        "city": {
            121: {"owner": 0},
            126: {"owner": 0},
        }
    }

    Coordinator([CartographerLogisticsAdvisor()]).gather(obs, info, bb)

    assert bb.logistics_plan["projected_city_count"] == 3
    assert bb.logistics_plan["priority"] == "produce_or_route_settlers"
    assert bb.latent_requests[-1]["subject"]["projected_city_count"] == 3


def test_arbiter_annotates_proposals_with_fusion_breakdown():
    bb = TeamBlackboard()
    proposal = Proposal(
        role_name="governor",
        ctrl_type="city",
        actor_id=11,
        action_name="produce Granary",
        score=0.5,
        extra={"source": DecisionSource.HEURISTIC},
    )

    priority = Arbiter().priority(proposal, bb)

    assert priority > 0
    assert isinstance(proposal.extra["fusion_score"], float)
    assert "goal_alignment" in proposal.extra["fusion"]


def test_fusion_rewards_governor_when_task_board_requests_city_output():
    bb = TeamBlackboard()
    bb.goals.expansion_weight = 0.8
    bb.goals.military_weight = 0.05
    bb.goals.tech_weight = 0.1
    bb.goals.diplomacy_weight = 0.05
    bb.tensor_task_board = {
        "tasks": [
            {
                "role": "governor",
                "tensor_agent": "city_growth_executor",
                "priority": 0.92,
            }
        ]
    }
    bb.territory_plan = {
        "posture": "create_settler_surface",
        "work_orders": [
            {
                "order": "ask_governor_for_settler_worker_output",
                "priority": 0.82,
            }
        ],
    }
    bb.rollout_plan = {"best_action": "grow_city_output"}

    proposal = Proposal(
        role_name="governor",
        ctrl_type="city",
        actor_id=129,
        action_name="produce Barracks",
        score=0.55,
        urgency=0.1,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "city_defense_executor",
        },
    )

    _score, parts = ProposalFusionScorer().score(proposal, bb)

    assert parts["coordination"] >= 0.8
    assert parts["tags"]["coordination_mode"] == "governor_city_output"
    assert parts["tags"]["coordination_territory_pressure"] == 0.82


def test_arbiter_uses_coordination_to_prevent_city_growth_starvation():
    bb = TeamBlackboard()
    bb.goals.expansion_weight = 0.8
    bb.goals.military_weight = 0.05
    bb.goals.tech_weight = 0.1
    bb.goals.diplomacy_weight = 0.05
    bb.tensor_task_board = {
        "tasks": [
            {
                "role": "governor",
                "tensor_agent": "city_growth_executor",
                "priority": 0.92,
            }
        ]
    }
    bb.territory_plan = {
        "posture": "create_settler_surface",
        "work_orders": [
            {
                "order": "ask_governor_for_settler_worker_output",
                "priority": 0.82,
            }
        ],
    }
    bb.rollout_plan = {"best_action": "grow_city_output"}
    governor = Proposal(
        role_name="governor",
        ctrl_type="city",
        actor_id=129,
        action_name="produce Barracks",
        score=0.55,
        urgency=0.1,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "city_defense_executor",
        },
    )
    drifting_engineer = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=201,
        action_name="move West",
        score=0.75,
        urgency=0.1,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "recon_executor",
        },
    )

    assert Arbiter().pick([governor, drifting_engineer], bb) is governor


def test_arbiter_handles_uncalibrated_tensor_scores_under_city_output_pressure():
    bb = TeamBlackboard()
    bb.goals.expansion_weight = 0.8
    bb.goals.military_weight = 0.05
    bb.goals.tech_weight = 0.1
    bb.goals.diplomacy_weight = 0.05
    bb.tensor_task_board = {
        "tasks": [
            {
                "role": "governor",
                "tensor_agent": "city_growth_executor",
                "priority": 0.92,
            }
        ]
    }
    bb.territory_plan = {
        "posture": "create_settler_surface",
        "work_orders": [
            {
                "order": "ask_governor_for_settler_worker_output",
                "priority": 0.82,
            }
        ],
    }
    governor = Proposal(
        role_name="governor",
        ctrl_type="city",
        actor_id=129,
        action_name="produce Barracks",
        score=0.001,
        urgency=0.1,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "city_defense_executor",
        },
    )
    drifting_engineer = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=201,
        action_name="move West",
        score=0.99,
        urgency=0.05,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "recon_executor",
        },
    )

    assert Arbiter().pick([governor, drifting_engineer], bb) is governor
    assert governor.extra["fusion"]["tags"]["affordance_floor"] == 0.20
    assert (
        drifting_engineer.extra["fusion"]["tags"]["coordination_mode"]
        == "engineer_deferred_to_city_output"
    )


def test_arbiter_uses_environment_frame_to_prevent_stage2_city_output_starvation():
    bb = TeamBlackboard()
    bb.goals.expansion_weight = 0.8
    bb.goals.military_weight = 0.05
    bb.goals.tech_weight = 0.1
    bb.goals.diplomacy_weight = 0.05
    bb.environment_frame = {
        "facts": {"cities": 3, "target_city_floor": 4},
        "pressures": {"expansion": 0.7},
        "affordances": {"can_choose_production": True},
        "tensor_directives": {
            "governor": [
                "queue_fourth_settler_before_wonder",
                "fourth_city_before_compounding",
            ],
        },
    }
    bb.tensor_task_board = {
        "tasks": [
            {
                "role": "governor",
                "tensor_agent": "city_growth_executor",
                "priority": 0.90,
                "objective": "produce settlers/workers/growth that enable the next city",
                "directive": "prefer settlers and workers before compounding",
            }
        ]
    }
    governor = Proposal(
        role_name="governor",
        ctrl_type="city",
        actor_id=129,
        action_name="produce Settlers",
        score=0.45,
        urgency=0.1,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "city_growth_executor",
        },
    )
    worker_drift = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=201,
        action_name="build road",
        score=0.90,
        urgency=0.05,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "worker_infrastructure_executor",
        },
    )

    assert Arbiter().pick([governor, worker_drift], bb) is governor
    assert governor.extra["fusion"]["tags"]["coordination_fourth_city_pressure"] >= 0.88
    assert (
        worker_drift.extra["fusion"]["tags"]["coordination_mode"]
        == "engineer_deferred_to_city_output"
    )


def test_arbiter_uses_fresh_advisor_city_count_when_environment_frame_lags():
    bb = TeamBlackboard()
    bb.goals.expansion_weight = 0.8
    bb.goals.military_weight = 0.05
    bb.goals.tech_weight = 0.1
    bb.goals.diplomacy_weight = 0.05
    bb.environment_frame = {
        "facts": {"cities": 2, "target_city_floor": 4},
        "pressures": {"expansion": 0.7},
        "affordances": {"can_choose_production": True},
        "tensor_directives": {"governor": ["prefer_settlers"]},
    }
    bb.territory_plan = {"city_count": 3, "posture": "connect_and_improve_core"}
    governor = Proposal(
        role_name="governor",
        ctrl_type="city",
        actor_id=136,
        action_name="produce Settlers",
        score=0.01,
        urgency=0.1,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "city_growth_executor",
        },
    )
    worker_drift = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=106,
        action_name="cultivate",
        score=0.72,
        urgency=0.05,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "worker_infrastructure_executor",
        },
    )

    assert Arbiter().pick([governor, worker_drift], bb) is governor
    assert governor.extra["fusion"]["tags"]["coordination_fourth_city_pressure"] == 0.9
    assert (
        worker_drift.extra["fusion"]["tags"]["coordination_mode"]
        == "engineer_deferred_to_city_output"
    )
    assert worker_drift.extra["fusion"]["tags"]["coordination_fourth_city_pressure"] == 0.9


def test_fusion_defers_engineer_micro_from_action_economy_plan():
    bb = TeamBlackboard()
    bb.goals.expansion_weight = 0.75
    bb.goals.military_weight = 0.05
    bb.goals.tech_weight = 0.10
    bb.goals.diplomacy_weight = 0.10
    bb.action_economy_plan = {
        "mode": "expansion_output_bottleneck",
        "unit_micro_budget": 0,
        "pressure": 0.86,
        "defer_engineer_tensor_agents": [
            "worker_infrastructure_executor",
            "recon_executor",
        ],
        "exempt_engineer_tensor_agents": ["settlement_executor"],
        "reason": "test bottleneck",
    }
    worker_drift = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=106,
        action_name="cultivate",
        score=0.95,
        urgency=0.05,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "worker_infrastructure_executor",
        },
    )

    score, parts = ProposalFusionScorer().score(worker_drift, bb)

    assert score < 0
    assert parts["tags"]["coordination_mode"] == "engineer_deferred_by_action_economy"
    assert parts["tags"]["action_economy_unit_micro_budget"] == 0


def test_fusion_allows_worker_infrastructure_during_city_queue_wait():
    bb = TeamBlackboard()
    bb.goals.expansion_weight = 0.75
    bb.action_economy_plan = {
        "mode": "expansion_output_bottleneck",
        "unit_micro_budget": 0,
        "pressure": 0.86,
        "defer_engineer_tensor_agents": ["recon_executor"],
        "exempt_engineer_tensor_agents": ["settlement_executor"],
        "evidence": {
            "city_count": 3,
            "target_city_floor": 4,
            "city_production_action_count": 0,
            "settlement_action_count": 0,
            "city_output_queue_wait": True,
            "live_city_output_surface": False,
        },
    }
    bb.territory_plan = {
        "posture": "create_settler_surface",
        "work_orders": [
            {
                "order": "improve_food_and_growth_tiles",
                "priority": 0.64,
            }
        ],
    }
    worker = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=106,
        action_name="cultivate",
        score=0.95,
        urgency=0.05,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "worker_infrastructure_executor",
        },
    )

    score, parts = ProposalFusionScorer().score(worker, bb)

    assert score > 0
    assert parts["tags"]["coordination_mode"] == "engineer_territory_output"


def test_arbiter_still_prefers_legal_settlement_surface_over_city_output():
    bb = TeamBlackboard()
    bb.goals.expansion_weight = 0.8
    bb.goals.military_weight = 0.05
    bb.goals.tech_weight = 0.1
    bb.goals.diplomacy_weight = 0.05
    bb.tensor_task_board = {
        "tasks": [
            {
                "role": "governor",
                "tensor_agent": "city_growth_executor",
                "priority": 0.92,
            },
            {
                "role": "engineer",
                "tensor_agent": "settlement_executor",
                "priority": 0.95,
            },
        ]
    }
    bb.territory_plan = {
        "posture": "settle_frontier_now",
        "work_orders": [
            {
                "order": "convert_legal_settler_surface_into_city",
                "priority": 0.9,
            }
        ],
    }
    bb.rollout_plan = {"best_action": "expand"}
    governor = Proposal(
        role_name="governor",
        ctrl_type="city",
        actor_id=129,
        action_name="produce Granary",
        score=0.55,
        urgency=0.1,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "city_growth_executor",
        },
    )
    settler = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=201,
        action_name="build city",
        score=0.75,
        urgency=0.1,
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "settlement_executor",
        },
    )

    assert Arbiter().pick([governor, settler], bb) is settler


def test_ownership_contract_rejects_sideways_domain_grabs():
    bad = Proposal(
        role_name="science",
        ctrl_type="city",
        actor_id=11,
        action_name="produce Library",
    )
    good = Proposal(
        role_name="governor",
        ctrl_type="city",
        actor_id=11,
        action_name="produce Library",
    )

    assert validate_proposal_ownership(bad).ok is False
    good_check = annotate_proposal_ownership(good)

    assert good_check.ok is True
    assert good.extra["ownership"]["shared_fields"] == [
        "goals",
        "opening_plan",
        "strategy_directive",
        "environment_frame",
        "city_plans",
        "fronts",
    ]


def test_civteam_snapshot_exposes_advisor_state_and_trace_features():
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
    action = team.act(obs, info)
    snap = team.snapshot()

    assert action[0] == "city"
    assert snap["city_plans"]["11"]["focus"] in {"settler", "science", "economy"}
    assert "fronts" in snap["trace"][-1]
    assert "strategic_flags" in snap["trace"][-1]
