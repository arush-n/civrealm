import pytest

from civrealm.civ_team import CivTeam
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.interaction import (
    ActionDecision,
    DecisionSource,
    coerce_decision,
    env_action_tuple,
    proposal_from_decision,
)
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.roles.diplomat import DiplomatRole
from civrealm.civ_team.roles.engineer import EngineerRole
from civrealm.civ_team.roles.executors import unit_selection
from civrealm.civ_team.roles.executors.settlement_route import (
    SettlementRouteChoice,
    best_settlement_route_choice,
)
from civrealm.civ_team.roles.executors.unit_selection import repair_engineer_task_alignment
from civrealm.civ_team.roles.governor import GovernorRole
from civrealm.civ_team.roles.military import MilitaryRole
from civrealm.civ_team.roles.science import ScienceRole
from civrealm.civ_team.runtime.observability.smoke_validator import validate_trace_records


def _ctx(info, observation=None, blackboard=None):
    return RoleContext(
        observation=observation or {},
        info=info,
        blackboard=blackboard or TeamBlackboard(),
        already_planned_actors=set(),
    )


def test_coerce_decision_normalizes_policy_tuple_and_clamps_score():
    decision = coerce_decision(
        ("move North", 1.4),
        ["move North", "sentry"],
        DecisionSource.TENSOR_POLICY,
        reason="unit policy",
    )

    assert decision.action_name == "move North"
    assert decision.score == 1.0
    assert decision.source == DecisionSource.TENSOR_POLICY
    assert decision.reason == "unit policy"


def test_coerce_decision_rejects_invalid_action_without_throwing():
    decision = coerce_decision(
        "not legal",
        ["move North"],
        DecisionSource.LLM,
    )

    assert decision.action_name is None
    assert decision.score == 0.0
    assert decision.source == DecisionSource.LLM


def test_proposal_from_decision_preserves_source_and_env_tuple_shape():
    decision = ActionDecision(
        "produce Settlers",
        0.8,
        DecisionSource.TENSOR_POLICY,
        reason="city policy",
        metadata={"city_id": 121},
    )

    proposal = proposal_from_decision(
        "governor",
        "city",
        121,
        decision,
        urgency=0.1,
    )

    assert proposal.extra["source"] == DecisionSource.TENSOR_POLICY
    assert proposal.extra["city_id"] == 121
    assert env_action_tuple(proposal) == ("city", 121, "produce Settlers")


def test_governor_policy_source_reaches_proposal_metadata():
    class FakePolicy:
        def __init__(self):
            self.calls = []

        def act_city(self, ctx, actor_id, legal):
            self.calls.append((actor_id, tuple(legal)))
            return "produce Settlers", 0.9

    policy = FakePolicy()
    info = {
        "available_actions": {
            "city": {
                121: {
                    "produce Settlers": True,
                    "produce Granary": True,
                }
            }
        }
    }

    proposals = GovernorRole(policy=policy).propose(_ctx(info))

    assert policy.calls == [(121, ("produce Settlers", "produce Granary"))]
    assert len(proposals) == 1
    assert proposals[0].action_name == "produce Settlers"
    assert proposals[0].extra["source"] == DecisionSource.TENSOR_POLICY
    assert proposals[0].extra["tensor_agent"] == "city_growth_executor"


def test_governor_tensor_agent_metadata_uses_selected_action_not_all_legal_options():
    class FakePolicy:
        def act_city(self, ctx, actor_id, legal):
            return "produce Settlers", 0.9

    bb = TeamBlackboard()
    bb.goals.build_focus = ["Warriors", "Barracks"]
    bb.goals.military_weight = 0.65
    info = {
        "available_actions": {
            "city": {
                121: {
                    "produce Settlers": True,
                    "produce Warriors": True,
                    "produce Barracks": True,
                }
            }
        }
    }

    proposals = GovernorRole(policy=FakePolicy()).propose(_ctx(info, blackboard=bb))

    assert len(proposals) == 1
    assert proposals[0].action_name == "produce Settlers"
    assert proposals[0].extra["tensor_agent"] == "city_growth_executor"


def test_governor_tensor_agent_metadata_tracks_selected_defense_action():
    class FakePolicy:
        def act_city(self, ctx, actor_id, legal):
            return "produce Warriors", 0.9

    info = {
        "available_actions": {
            "city": {
                121: {
                    "produce Settlers": True,
                    "produce Warriors": True,
                }
            }
        }
    }

    proposals = GovernorRole(policy=FakePolicy()).propose(_ctx(info))

    assert len(proposals) == 1
    assert proposals[0].action_name == "produce Warriors"
    assert proposals[0].extra["tensor_agent"] == "city_defense_executor"


def test_governor_allows_size_one_population_cost_queue_choices():
    class InspectingPolicy:
        def __init__(self):
            self.legal = None

        def act_city(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.9

    policy = InspectingPolicy()
    observation = {"city": {121: {"owner": 0, "size": 1}}}
    info = {
        "available_actions": {
            "city": {
                121: {
                    "produce Settlers": True,
                    "produce Workers": True,
                    "produce Warriors": True,
                }
            }
        }
    }

    proposals = GovernorRole(policy=policy).propose(_ctx(info, observation=observation))

    assert policy.legal == ("produce Settlers", "produce Workers", "produce Warriors")
    assert len(proposals) == 1
    assert proposals[0].action_name == "produce Settlers"
    assert proposals[0].extra["candidate_legal_actions"] == [
        "produce Settlers",
        "produce Workers",
        "produce Warriors",
    ]
    assert proposals[0].extra["raw_legal_count"] == 3
    assert proposals[0].extra["growth_block_reason"] is None
    assert proposals[0].extra["city_action_safety"]["growth_blocked"] is False
    assert proposals[0].extra["actor_context"]["growth_blocked"] is False


def test_governor_can_switch_size_one_defender_queue_to_settler_queue():
    class InspectingPolicy:
        def __init__(self):
            self.called = False

        def act_city(self, ctx, actor_id, legal):
            self.called = True
            return legal[0], 0.9

    policy = InspectingPolicy()
    bb = TeamBlackboard()
    observation = {"city": {121: {"owner": 0, "size": 1}}}
    info = {
        "llm_info": {
            "city": {
                121: {"observations": {"producing": "Warriors"}},
            }
        },
        "available_actions": {
            "city": {
                121: {
                    "produce Settlers": True,
                    "produce Barracks": True,
                    "produce Coinage": True,
                }
            }
        },
    }

    proposals = GovernorRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert policy.called is True
    assert proposals[0].action_name == "produce_Settlers"
    assert proposals[0].extra["candidate_legal_actions"] == [
        "produce_Settlers",
        "produce_Barracks",
        "produce_Coinage",
    ]
    assert "governor.safety_abstain.preserve_current_queue" not in bb.metrics


def test_governor_blocks_low_value_size_one_buy_production():
    class InspectingPolicy:
        def __init__(self):
            self.called = False

        def act_city(self, ctx, actor_id, legal):
            self.called = True
            return legal[0], 0.9

    policy = InspectingPolicy()
    bb = TeamBlackboard()
    observation = {"city": {121: {"owner": 0, "size": 1}}}
    info = {
        "llm_info": {
            "city": {
                121: {"observations": {"producing": "Warriors"}},
            }
        },
        "available_actions": {
            "city": {
                121: {
                    "city buy production": True,
                    "city unwork 18 1 2": True,
                }
            }
        },
    }

    proposals = GovernorRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert proposals == []
    assert policy.called is False
    assert bb.metrics["governor.low_value_buy.blocked_action"] == 1.0
    assert bb.metrics["governor.tile_micro.blocked_action"] == 1.0


def test_governor_blocks_low_value_growth_incubation_swaps():
    class InspectingPolicy:
        def __init__(self):
            self.called = False

        def act_city(self, ctx, actor_id, legal):
            self.called = True
            return legal[0], 0.9

    policy = InspectingPolicy()
    bb = TeamBlackboard()
    bb.city_plans = {
        121: {
            "focus": "growth_incubation",
            "keywords": ["growth", "food", "low commitment"],
            "threat": 0.0,
        }
    }
    observation = {"city": {121: {"owner": 0, "size": 1}}}
    info = {
        "available_actions": {
            "city": {
                121: {
                    "city unwork 18 1 2": True,
                    "city buy production": True,
                    "produce Settlers": True,
                    "produce Barracks": True,
                    "produce Coinage": True,
                }
            }
        },
    }

    proposals = GovernorRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert policy.called is True
    assert proposals[0].action_name == "produce Settlers"
    assert proposals[0].extra["candidate_legal_actions"] == ["produce Settlers"]
    assert bb.metrics["governor.population_risk.blocked_action"] == 1.0
    assert bb.metrics["governor.growth_incubation_low_value.blocked_action"] == 2.0
    assert bb.metrics["governor.tile_micro.blocked_action"] == 1.0


def test_governor_allows_size_one_buy_production_under_real_threat():
    class InspectingPolicy:
        def __init__(self):
            self.legal = None

        def act_city(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.9

    policy = InspectingPolicy()
    bb = TeamBlackboard()
    bb.fronts = {"max_threat": 0.75}
    observation = {"city": {121: {"owner": 0, "size": 1}}}
    info = {
        "llm_info": {
            "city": {
                121: {"observations": {"producing": "Warriors"}},
            }
        },
        "available_actions": {
            "city": {
                121: {
                    "city buy production": True,
                    "city unwork 18 1 2": True,
                }
            }
        },
    }

    proposals = GovernorRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert policy.legal == ("city_buy_production",)
    assert proposals[0].action_name == "city_buy_production"
    assert "governor.low_value_buy.blocked_action" not in bb.metrics
    assert bb.metrics["governor.tile_micro.blocked_action"] == 1.0


def test_governor_allows_stage2_size_one_settler_buy_under_action_economy():
    class GranaryPolicy:
        def __init__(self):
            self.legal = None

        def act_city(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return "produce Granary", 0.9

    policy = GranaryPolicy()
    bb = TeamBlackboard()
    bb.action_economy_plan = {
        "mode": "expansion_output_bottleneck",
        "unit_micro_budget": 0,
        "pressure": 0.90,
        "evidence": {
            "city_count": 3,
            "target_city_floor": 4,
        },
    }
    bb.tensor_task_board = {
        "tasks": [
            {
                "task_id": "21:city_growth_executor:0",
                "role": "governor",
                "tensor_agent": "city_growth_executor",
                "priority": 0.95,
                "objective": "increase city count without losing legal tempo",
                "directive": "rush settler queues when the empire is below its target city floor",
                "expected_action_categories": ["city_growth"],
            }
        ]
    }
    bb.turn = 21
    bb.interaction_trace.append({
        "turn": 18,
        "action": {
            "ctrl_type": "city",
            "actor_id": 136,
            "action_name": "produce Settlers",
        },
    })
    observation = {"city": {136: {"owner": 0, "size": 1}}}
    info = {
        "available_actions": {
            "city": {
                136: {
                    "city buy production": True,
                    "produce Granary": True,
                }
            }
        },
    }

    proposals = GovernorRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert policy.legal == ("city buy production", "produce Granary")
    assert proposals[0].action_name == "city buy production"
    assert proposals[0].extra["source"] == DecisionSource.TENSOR_POLICY
    repair = proposals[0].extra["task_alignment_repair"]
    assert repair["repaired_action"] == "city buy production"
    assert "governor.population_risk.blocked_action" not in bb.metrics


def test_governor_does_not_preserve_stage2_settler_queue_when_buy_is_allowed():
    class InspectingPolicy:
        def __init__(self):
            self.legal = None

        def act_city(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return "city buy production", 0.9

    policy = InspectingPolicy()
    bb = TeamBlackboard()
    bb.action_economy_plan = {
        "mode": "expansion_output_bottleneck",
        "pressure": 0.90,
        "evidence": {
            "city_count": 3,
            "target_city_floor": 4,
        },
    }
    bb.turn = 20
    bb.interaction_trace.append({
        "turn": 17,
        "action": {
            "ctrl_type": "city",
            "actor_id": 135,
            "action_name": "produce Settlers",
        },
    })
    observation = {"city": {135: {"owner": 0, "size": 1}}}
    info = {
        "available_actions": {
            "city": {
                135: {
                    "city buy production": True,
                }
            }
        },
    }

    proposals = GovernorRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert policy.legal == ("city buy production",)
    assert proposals[0].action_name == "city buy production"
    assert proposals[0].extra["actor_context"]["queue_completion_candidate"] is True
    assert "governor.safety_abstain.preserve_current_queue" not in bb.metrics


def test_governor_allows_projected_shortfall_settler_buy():
    class InspectingPolicy:
        def __init__(self):
            self.legal = None

        def act_city(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return "city buy production", 0.9

    policy = InspectingPolicy()
    bb = TeamBlackboard()
    bb.action_economy_plan = {
        "mode": "expansion_output_bottleneck",
        "pressure": 0.90,
        "evidence": {
            "city_count": 2,
            "target_city_floor": 4,
            "settlement_action_count": 1,
        },
    }
    bb.turn = 14
    bb.interaction_trace.append({
        "turn": 11,
        "action": {
            "ctrl_type": "city",
            "actor_id": 121,
            "action_name": "produce Settlers",
        },
    })
    observation = {"city": {121: {"owner": 0, "size": 1}}}
    info = {
        "available_actions": {
            "city": {
                121: {
                    "city buy production": True,
                }
            }
        },
    }

    proposals = GovernorRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert policy.legal == ("city buy production",)
    assert proposals[0].action_name == "city buy production"
    assert proposals[0].extra["city_action_safety"]["queue_completion_candidate"] is True
    assert "governor.population_risk.blocked_action" not in bb.metrics


def test_governor_preserves_size_one_population_cost_queue_when_only_bad_swaps_exist():
    class InspectingPolicy:
        def __init__(self):
            self.legal = None

        def act_city(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.9

    policy = InspectingPolicy()
    observation = {"city": {121: {"owner": 0, "size": 1}}}
    info = {
        "llm_info": {
            "city": {
                121: {"observations": {"producing": "Settlers"}},
            }
        },
        "available_actions": {
            "city": {
                121: {
                    "city buy production": True,
                    "city work 18 1 2": True,
                    "produce Warriors": True,
                }
            }
        },
    }

    bb = TeamBlackboard()
    proposals = GovernorRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert proposals == []
    assert policy.legal is None
    assert bb.metrics["governor.safety_abstain.preserve_current_queue"] == 1.0
    assert bb.metrics["tensor_agent.non_action.city_growth_executor"] == 1.0
    assert bb.coordination_trace[-1]["kind"] == "governor_queue_preservation"
    assert bb.coordination_trace[-1]["data"]["reason"] == "size_1_existing_population_cost_queue"


def test_governor_preserves_remembered_size_one_settler_queue_when_current_production_missing():
    class InspectingPolicy:
        def __init__(self):
            self.legal = None

        def act_city(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.9

    policy = InspectingPolicy()
    bb = TeamBlackboard()
    bb.turn = 7
    bb.interaction_trace.append({
        "turn": 3,
        "action": {
            "ctrl_type": "city",
            "actor_id": 125,
            "action_name": "produce Settlers",
        },
    })
    observation = {"city": {125: {"owner": 0, "size": 1}}}
    info = {
        "available_actions": {
            "city": {
                125: {
                    "produce Warriors": True,
                    "produce Barracks": True,
                    "produce Coinage": True,
                }
            }
        },
    }

    proposals = GovernorRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert proposals == []
    assert policy.legal is None
    assert bb.metrics["governor.safety_abstain.preserve_current_queue"] == 1.0
    assert bb.coordination_trace[-1]["data"]["current_production"] is None
    assert bb.coordination_trace[-1]["data"]["remembered_production"] == "Settlers"
    assert bb.coordination_trace[-1]["data"]["effective_production"] == "Settlers"
    assert bb.coordination_trace[-1]["data"]["reason"] == "size_1_existing_population_cost_queue"


def test_governor_allows_granary_escape_from_size_one_population_cost_queue():
    class InspectingPolicy:
        def __init__(self):
            self.legal = None

        def act_city(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return "produce_Granary", 0.9

    policy = InspectingPolicy()
    observation = {"city": {121: {"owner": 0, "size": 1}}}
    info = {
        "llm_info": {
            "city": {
                121: {"observations": {"producing": "Settlers"}},
            }
        },
        "available_actions": {
            "city": {
                121: {
                    "city buy production": True,
                    "produce Granary": True,
                    "produce Warriors": True,
                }
            }
        },
    }

    proposals = GovernorRole(policy=policy).propose(_ctx(info, observation=observation))

    assert len(proposals) == 1
    assert policy.legal == ("produce_Granary", "produce_Warriors")
    assert proposals[0].action_name == "produce_Granary"
    assert proposals[0].extra["tensor_agent"] == "city_growth_executor"


def test_governor_filters_untrained_city_micro_and_sell_actions():
    class InspectingPolicy:
        def __init__(self):
            self.legal = None

        def act_city(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.9

    policy = InspectingPolicy()
    observation = {"city": {121: {"owner": 0, "size": 3}}}
    info = {
        "available_actions": {
            "city": {
                121: {
                    "city work 18 1 2": True,
                    "city unwork 18 1 2": True,
                    "city change specialist 0": True,
                    "city sell improvement Barracks": True,
                    "produce Warriors": True,
                }
            }
        }
    }

    proposals = GovernorRole(policy=policy).propose(_ctx(info, observation=observation))

    assert policy.legal == ("produce Warriors",)
    assert len(proposals) == 1
    assert proposals[0].action_name == "produce Warriors"
    assert proposals[0].extra["city_action_safety"]["blocked_reasons"]["specialist_micro"] == 1


def test_governor_exposes_city_micro_when_policy_declares_support():
    class CityMicroPolicy:
        allow_city_tile_micro = True

        def __init__(self):
            self.legal = None

        def act_city(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return "city unwork 18 1 2", 0.9

    policy = CityMicroPolicy()
    observation = {"city": {121: {"owner": 0, "size": 1}}}
    info = {
        "available_actions": {
            "city": {
                121: {
                    "city unwork 18 1 2": True,
                    "produce Warriors": True,
                }
            }
        }
    }

    proposals = GovernorRole(policy=policy).propose(_ctx(info, observation=observation))

    assert policy.legal == ("city unwork 18 1 2", "produce Warriors")
    assert len(proposals) == 1
    assert proposals[0].action_name == "city unwork 18 1 2"
    assert proposals[0].extra["tensor_agent"] == "city_micro_executor"


def test_governor_throttles_repeated_city_micro_even_when_supported():
    class InspectingPolicy:
        allow_city_tile_micro = True

        def __init__(self):
            self.legal = None

        def act_city(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.9

    policy = InspectingPolicy()
    bb = TeamBlackboard()
    bb.turn = 7
    bb.interaction_trace.append({
        "turn": 6,
        "action": {
            "ctrl_type": "city",
            "actor_id": 121,
            "action_name": "city work 18 1 2",
        },
    })
    observation = {"city": {121: {"owner": 0, "size": 1}}}
    info = {
        "available_actions": {
            "city": {
                121: {
                    "city unwork 18 1 2": True,
                    "produce Warriors": True,
                }
            }
        }
    }

    proposals = GovernorRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert policy.legal == ("produce Warriors",)
    assert len(proposals) == 1
    assert proposals[0].action_name == "produce Warriors"
    assert bb.metrics["governor.city_micro_cooldown.blocked_action"] == 1.0


def test_governor_invalid_tensor_choice_records_fallback_metric():
    class BadPolicy:
        def act_city(self, ctx, actor_id, legal):
            return "not legal", 0.9

    bb = TeamBlackboard()
    info = {
        "available_actions": {
            "city": {
                121: {
                    "produce Settlers": True,
                    "produce Granary": True,
                }
            }
        }
    }

    proposals = GovernorRole(policy=BadPolicy()).propose(_ctx(info, blackboard=bb))

    assert len(proposals) == 1
    assert proposals[0].extra["source"] == DecisionSource.HEURISTIC
    assert proposals[0].extra["model_repair"] is True
    assert proposals[0].extra["repair_from_model_failure"] is True
    assert bb.metrics["fallback.invalid_tensor"] == 1.0


def test_military_suppresses_no_threat_movement_without_defense_task():
    class InspectingPolicy:
        def __init__(self):
            self.called = False

        def act_unit(self, ctx, actor_id, legal):
            self.called = True
            return legal[0], 0.8

    policy = InspectingPolicy()
    bb = TeamBlackboard()
    bb.fronts = {"max_threat": 0.0}
    info = {"available_actions": {"unit": {100: {"move West": True}}}}
    observation = {"unit": {100: {"type_rule_name": "Warriors"}}}

    proposals = MilitaryRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert proposals == []
    assert policy.called is False
    assert bb.metrics["military.no_threat.suppressed_movement"] == 1.0


def test_military_allows_no_threat_defensive_posture_actions():
    class InspectingPolicy:
        def __init__(self):
            self.legal = None

        def act_unit(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.8

    policy = InspectingPolicy()
    bb = TeamBlackboard()
    bb.fronts = {"max_threat": 0.0}
    info = {
        "available_actions": {
            "unit": {100: {"move West": True, "fortify": True}},
        }
    }
    observation = {"unit": {100: {"type_rule_name": "Warriors"}}}

    proposals = MilitaryRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert policy.legal == ("fortify",)
    assert proposals[0].action_name == "fortify"


def test_military_allows_movement_under_visible_threat():
    class InspectingPolicy:
        def __init__(self):
            self.legal = None

        def act_unit(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.8

    policy = InspectingPolicy()
    bb = TeamBlackboard()
    bb.fronts = {"max_threat": 0.50}
    info = {"available_actions": {"unit": {100: {"move West": True}}}}
    observation = {"unit": {100: {"type_rule_name": "Warriors"}}}

    proposals = MilitaryRole(policy=policy).propose(
        _ctx(info, observation=observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert policy.legal == ("move West",)
    assert proposals[0].action_name == "move West"


def test_engineer_policy_receives_actor_id_not_unit_name():
    class FakePolicy:
        def __init__(self):
            self.actor_id = None

        def act_unit(self, ctx, actor_id, legal):
            self.actor_id = actor_id
            return "build city", 0.8

    policy = FakePolicy()
    info = {
        "available_actions": {
            "unit": {
                100: {
                    "build city": True,
                    "move North": True,
                }
            }
        }
    }
    observation = {"unit": {100: {"type_rule_name": "Settlers"}}}

    proposals = EngineerRole(policy=policy).propose(_ctx(info, observation))

    assert policy.actor_id == 100
    assert len(proposals) == 1
    assert proposals[0].action_name == "build city"
    assert proposals[0].extra["source"] == DecisionSource.TENSOR_POLICY


def test_engineer_repairs_settlement_tensor_action_to_task_aligned_move():
    class BadSettlementPolicy:
        def act_unit(self, ctx, actor_id, legal):
            return "plant", 0.9

    bb = TeamBlackboard()
    bb.tensor_task_board = {
        "tasks": [
            {
                "task_id": "1:settlement_executor:0",
                "role": "engineer",
                "tensor_agent": "settlement_executor",
                "priority": 0.9,
                "expected_action_categories": ["settlement", "exploration"],
            }
        ]
    }
    info = {
        "available_actions": {
            "unit": {
                133: {
                    "plant": True,
                    "keep activity": True,
                    "move West": True,
                    "move North": True,
                }
            }
        }
    }
    observation = {"unit": {133: {"type_rule_name": "Settlers"}}}

    proposals = EngineerRole(policy=BadSettlementPolicy()).propose(
        _ctx(info, observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert proposals[0].action_name == "move West"
    assert proposals[0].extra["source"] == DecisionSource.TENSOR_POLICY
    repair = proposals[0].extra["task_alignment_repair"]
    assert repair["original_action"] == "plant"
    assert repair["repaired_action"] == "move West"
    assert bb.metrics["tensor.task_alignment_repaired.settlement_executor"] == 1.0


def test_engineer_keeps_infrastructure_tensor_action_when_task_aligned():
    class InfrastructurePolicy:
        def act_unit(self, ctx, actor_id, legal):
            return "plant", 0.9

    bb = TeamBlackboard()
    bb.tensor_task_board = {
        "tasks": [
            {
                "task_id": "1:worker_infrastructure_executor:0",
                "role": "engineer",
                "tensor_agent": "worker_infrastructure_executor",
                "priority": 0.9,
                "expected_action_categories": ["infrastructure"],
            }
        ]
    }
    info = {
        "available_actions": {
            "unit": {
                106: {
                    "plant": True,
                    "move West": True,
                }
            }
        }
    }
    observation = {"unit": {106: {"type_rule_name": "Workers"}}}

    proposals = EngineerRole(policy=InfrastructurePolicy()).propose(
        _ctx(info, observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert proposals[0].action_name == "plant"
    assert "task_alignment_repair" not in proposals[0].extra
    assert "tensor.task_alignment_repaired.worker_infrastructure_executor" not in bb.metrics


def test_engineer_repairs_settler_move_toward_known_target():
    bb = TeamBlackboard()
    ctx = _ctx({}, blackboard=bb)
    decision = ActionDecision(
        "move South",
        0.9,
        DecisionSource.TENSOR_POLICY,
        reason="settlement policy",
        metadata={
            "unit_position": {"x": 10, "y": 10},
            "target_position": {"x": 12, "y": 10},
        },
    )
    tasks = [
        {
            "task_id": "9:settlement_executor:0",
            "role": "engineer",
            "tensor_agent": "settlement_executor",
            "priority": 0.9,
            "expected_action_categories": ["settlement", "exploration"],
        }
    ]

    repaired = repair_engineer_task_alignment(
        ctx,
        156,
        decision,
        ["move South", "move East", "move West"],
        tasks,
        "settlement_executor",
    )

    assert repaired.action_name == "move East"
    assert repaired.source == DecisionSource.TENSOR_POLICY
    repair = repaired.metadata["route_alignment_repair"]
    assert repair["original_action"] == "move South"
    assert repair["repaired_action"] == "move East"
    assert repair["route_report"]["mode"] == "known_target"
    assert bb.metrics["tensor.route_alignment_repaired.settlement_executor"] == 1.0


def test_engineer_repairs_settler_route_from_map_when_no_target_is_known():
    class WanderingSettlementPolicy:
        def act_unit(self, ctx, actor_id, legal):
            return "move West", 0.9

    bb = TeamBlackboard()
    bb.tensor_task_board = {
        "tasks": [
            {
                "task_id": "18:settlement_executor:0",
                "role": "engineer",
                "tensor_agent": "settlement_executor",
                "priority": 0.9,
                "objective": "settle the next city from live map affordances",
                "expected_action_categories": ["settlement", "exploration"],
            }
        ]
    }
    status = [[2 for _ in range(20)] for _ in range(20)]
    terrain = [[1 for _ in range(20)] for _ in range(20)]
    city_owner = [[255 for _ in range(20)] for _ in range(20)]
    output = [[[1, 1, 1] for _ in range(20)] for _ in range(20)]
    output[12][10] = [5, 3, 2]
    observation = {
        "unit": {
            156: {
                "type_rule_name": "Settlers",
                "x": 10,
                "y": 10,
                "owner": 0,
            }
        },
        "city": {
            121: {
                "owner": 0,
                "x": 7,
                "y": 10,
                "size": 2,
            }
        },
        "map": {
            "status": status,
            "terrain": terrain,
            "city_owner": city_owner,
            "output": output,
        },
    }
    info = {
        "turn": 30,
        "my_player_id": 0,
        "available_actions": {
            "unit": {
                156: {
                    "move West": True,
                    "move East": True,
                    "move South": True,
                }
            }
        },
    }

    proposals = EngineerRole(policy=WanderingSettlementPolicy()).propose(
        _ctx(info, observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert proposals[0].action_name == "move East"
    assert proposals[0].extra["source"] == DecisionSource.TENSOR_POLICY
    repair = proposals[0].extra["route_alignment_repair"]
    assert repair["original_action"] == "move West"
    assert repair["repaired_action"] == "move East"
    assert repair["route_report"]["mode"] == "site_value"
    assert bb.metrics["tensor.route_alignment_repaired.settlement_executor"] == 1.0


def test_engineer_route_critic_overrides_low_confidence_settler_move(monkeypatch):
    bb = TeamBlackboard()
    ctx = _ctx({}, blackboard=bb)
    task = {
        "task_id": "19:settlement_executor:0",
        "role": "engineer",
        "tensor_agent": "settlement_executor",
        "priority": 0.9,
        "expected_action_categories": ["settlement", "exploration"],
    }

    def fake_route_choice(ctx, actor_id, legal, tasks, metadata):
        return SettlementRouteChoice(
            "move NorthWest",
            0.38,
            dict(task),
            {
                "mode": "site_value",
                "current": {"x": 4, "y": 36},
                "action_scores": [
                    {"action": "move NorthWest", "score": 0.38},
                    {"action": "move West", "score": 0.30},
                ],
            },
        )

    def fake_route_score(ctx, actor_id, action_name, tasks, metadata):
        return 0.30 if action_name == "move West" else 0.38

    monkeypatch.setattr(unit_selection, "best_settlement_route_choice", fake_route_choice)
    monkeypatch.setattr(unit_selection, "settlement_route_action_score", fake_route_score)
    decision = ActionDecision(
        "move West",
        0.01,
        DecisionSource.TENSOR_POLICY,
        reason="settlement policy",
        metadata={
            "city_count": 3,
            "target_city_floor": 4,
            "tensor_agent": "settlement_executor",
        },
    )

    repaired = repair_engineer_task_alignment(
        ctx,
        132,
        decision,
        ["move West", "move NorthWest", "move South"],
        [task],
        "settlement_executor",
    )

    assert repaired.action_name == "move NorthWest"
    assert repaired.source == DecisionSource.TENSOR_POLICY
    assert repaired.metadata["route_alignment_repair"]["selected_task_fit"] == 0.30
    assert bb.metrics["tensor.route_alignment_repaired.settlement_executor"] == 1.0


def test_engineer_route_critic_does_not_override_confident_settler_move(monkeypatch):
    bb = TeamBlackboard()
    ctx = _ctx({}, blackboard=bb)
    task = {
        "task_id": "19:settlement_executor:0",
        "role": "engineer",
        "tensor_agent": "settlement_executor",
        "priority": 0.9,
        "expected_action_categories": ["settlement", "exploration"],
    }

    def fake_route_choice(ctx, actor_id, legal, tasks, metadata):
        return SettlementRouteChoice(
            "move NorthWest",
            0.38,
            dict(task),
            {"mode": "site_value", "action_scores": []},
        )

    monkeypatch.setattr(unit_selection, "best_settlement_route_choice", fake_route_choice)
    decision = ActionDecision(
        "move West",
        0.90,
        DecisionSource.TENSOR_POLICY,
        reason="settlement policy",
        metadata={
            "city_count": 3,
            "target_city_floor": 4,
            "tensor_agent": "settlement_executor",
        },
    )

    repaired = repair_engineer_task_alignment(
        ctx,
        132,
        decision,
        ["move West", "move NorthWest", "move South"],
        [task],
        "settlement_executor",
    )

    assert repaired.action_name == "move West"
    assert "route_alignment_repair" not in repaired.metadata
    assert "tensor.route_alignment_repaired.settlement_executor" not in bb.metrics


def test_settlement_route_prefers_directional_momentum_when_scores_are_close():
    bb = TeamBlackboard()
    task = {
        "task_id": "20:settlement_executor:0",
        "role": "engineer",
        "tensor_agent": "settlement_executor",
        "priority": 0.9,
        "expected_action_categories": ["settlement", "exploration"],
    }
    status = [[2 for _ in range(12)] for _ in range(12)]
    terrain = [[1 for _ in range(12)] for _ in range(12)]
    city_owner = [[255 for _ in range(12)] for _ in range(12)]
    output = [[[1, 1, 1] for _ in range(12)] for _ in range(12)]
    observation = {
        "unit": {132: {"type_rule_name": "Settlers", "x": 6, "y": 6, "owner": 0}},
        "city": {121: {"owner": 0, "x": 6, "y": 9, "size": 2}},
        "map": {
            "status": status,
            "terrain": terrain,
            "city_owner": city_owner,
            "output": output,
        },
    }
    ctx = _ctx(
        {"turn": 16, "my_player_id": 0},
        observation=observation,
        blackboard=bb,
    )

    choice = best_settlement_route_choice(
        ctx,
        132,
        ["move NorthWest", "move West"],
        [task],
        {
            "unit_position": {"x": 6, "y": 6},
            "last_move": "move northwest",
            "city_count": 2,
            "target_city_floor": 4,
        },
    )

    assert choice is not None
    assert choice.action_name == "move NorthWest"


def test_settlement_route_falls_back_to_momentum_when_no_site_is_known():
    bb = TeamBlackboard()
    task = {
        "task_id": "21:settlement_executor:0",
        "role": "engineer",
        "tensor_agent": "settlement_executor",
        "priority": 0.9,
        "expected_action_categories": ["settlement", "exploration"],
    }
    ctx = _ctx(
        {"turn": 16, "my_player_id": 0},
        observation={
            "unit": {132: {"type_rule_name": "Settlers", "x": 4, "y": 36, "owner": 0}},
            "city": {121: {"owner": 0, "x": 5, "y": 37, "size": 2}},
        },
        blackboard=bb,
    )

    choice = best_settlement_route_choice(
        ctx,
        132,
        ["move NorthWest", "move West", "move SouthEast"],
        [task],
        {
            "unit_position": {"x": 4, "y": 36},
            "last_move": "move northwest",
            "city_count": 2,
            "target_city_floor": 4,
        },
    )

    assert choice is not None
    assert choice.action_name == "move NorthWest"
    assert choice.report["mode"] == "fallback_momentum_no_known_site"


def test_governor_repairs_granary_to_task_aligned_settler_output():
    class GranaryPolicy:
        def act_city(self, ctx, actor_id, legal):
            return legal[1], 0.9

    bb = TeamBlackboard()
    bb.tensor_task_board = {
        "tasks": [
            {
                "task_id": "12:city_growth_executor:0",
                "role": "governor",
                "tensor_agent": "city_growth_executor",
                "priority": 0.95,
                "objective": "produce settlers/workers/growth that enable the next city",
                "directive": "prefer settlers, workers, and growth infrastructure over coinage",
                "expected_action_categories": ["city_growth"],
            }
        ]
    }
    info = {
        "available_actions": {
            "city": {
                121: {
                    "produce Settlers": True,
                    "produce Granary": True,
                    "produce Marketplace": True,
                }
            }
        }
    }
    observation = {"city": {121: {"size": 3}}}

    proposals = GovernorRole(policy=GranaryPolicy()).propose(
        _ctx(info, observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert proposals[0].action_name == "produce Settlers"
    assert proposals[0].extra["source"] == DecisionSource.TENSOR_POLICY
    repair = proposals[0].extra["task_alignment_repair"]
    assert repair["original_action"] == "produce Granary"
    assert repair["repaired_action"] == "produce Settlers"
    assert bb.metrics["tensor.task_alignment_repaired.city_growth_executor"] == 1.0


def test_governor_repairs_to_buy_settler_queue_when_next_city_task_active():
    class GranaryPolicy:
        def act_city(self, ctx, actor_id, legal):
            return legal[1], 0.9

    bb = TeamBlackboard()
    bb.tensor_task_board = {
        "tasks": [
            {
                "task_id": "33:city_growth_executor:0",
                "role": "governor",
                "tensor_agent": "city_growth_executor",
                "priority": 0.95,
                "objective": "increase city count without losing legal tempo",
                "directive": "rush settler queues when the empire is below its target city floor",
                "expected_action_categories": ["city_growth"],
            }
        ]
    }
    info = {
        "llm_info": {
            "city": {
                134: {
                    "observations": {"producing": "Settlers"},
                }
            }
        },
        "available_actions": {
            "city": {
                134: {
                    "city buy production": True,
                    "produce Granary": True,
                    "produce Marketplace": True,
                }
            }
        },
    }
    observation = {"city": {134: {"size": 3}}}

    proposals = GovernorRole(policy=GranaryPolicy()).propose(
        _ctx(info, observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert proposals[0].action_name == "city_buy_production"
    assert proposals[0].extra["source"] == DecisionSource.TENSOR_POLICY
    repair = proposals[0].extra["task_alignment_repair"]
    assert repair["original_action"] == "produce_Granary"
    assert repair["repaired_action"] == "city_buy_production"


def test_governor_repairs_economy_choice_with_active_growth_role_task():
    class MarketplacePolicy:
        def act_city(self, ctx, actor_id, legal):
            return "produce Marketplace", 0.9

    bb = TeamBlackboard()
    bb.tensor_task_board = {
        "tasks": [
            {
                "task_id": "42:city_growth_executor:0",
                "role": "governor",
                "tensor_agent": "city_growth_executor",
                "priority": 0.96,
                "objective": "produce settlers/workers/growth that enable the next city",
                "directive": "prefer settlers before compounding",
                "expected_action_categories": ["city_growth"],
            }
        ]
    }
    info = {
        "available_actions": {
            "city": {
                121: {
                    "produce Settlers": True,
                    "produce Marketplace": True,
                }
            }
        }
    }
    observation = {"city": {121: {"size": 3}}}

    proposals = GovernorRole(policy=MarketplacePolicy()).propose(
        _ctx(info, observation, blackboard=bb)
    )

    assert len(proposals) == 1
    assert proposals[0].action_name == "produce Settlers"
    assert proposals[0].extra["source"] == DecisionSource.TENSOR_POLICY
    assert proposals[0].extra["tensor_agent"] == "city_growth_executor"
    repair = proposals[0].extra["task_alignment_repair"]
    assert repair["original_action"] == "produce Marketplace"
    assert repair["repaired_action"] == "produce Settlers"


def test_engineer_policy_suppresses_repeated_same_turn_move():
    class FirstLegalPolicy:
        def __init__(self):
            self.legal = None

        def act_unit(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.8

    bb = TeamBlackboard()
    bb.begin_turn(1)
    bb.interaction_trace.append({
        "turn": 1,
        "action": {
            "ctrl_type": "unit",
            "actor_id": 116,
            "action_name": "move West",
        },
    })
    policy = FirstLegalPolicy()
    info = {
        "available_actions": {
            "unit": {
                116: {
                    "move West": True,
                    "move North": True,
                    "sentry": True,
                }
            }
        }
    }
    observation = {"unit": {116: {"type_rule_name": "Explorer"}}}

    proposals = EngineerRole(policy=policy).propose(
        _ctx(info, observation, blackboard=bb)
    )

    assert policy.legal == ("move North", "sentry")
    assert proposals[0].action_name == "move North"
    assert proposals[0].extra["source"] == DecisionSource.TENSOR_POLICY
    assert bb.metrics["tensor.anti_repeat.suppressed"] == 1.0


def test_engineer_policy_suppresses_cross_turn_backtracking_move():
    class FirstLegalPolicy:
        def __init__(self):
            self.legal = None

        def act_unit(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.8

    bb = TeamBlackboard()
    bb.begin_turn(2)
    bb.interaction_trace.append({
        "turn": 1,
        "action": {
            "ctrl_type": "unit",
            "actor_id": 116,
            "action_name": "move NorthEast",
        },
    })
    policy = FirstLegalPolicy()
    info = {
        "available_actions": {
            "unit": {
                116: {
                    "move SouthWest": True,
                    "move East": True,
                    "move South": True,
                }
            }
        }
    }
    observation = {"unit": {116: {"type_rule_name": "Explorer"}}}

    proposals = EngineerRole(policy=policy).propose(
        _ctx(info, observation, blackboard=bb)
    )

    assert policy.legal == ("move East", "move South")
    assert proposals[0].action_name == "move East"
    assert proposals[0].extra["source"] == DecisionSource.TENSOR_POLICY
    assert bb.metrics["tensor.anti_backtrack.suppressed"] == 1.0


def test_engineer_policy_prefers_unused_same_turn_movement_direction():
    class FirstLegalPolicy:
        def __init__(self):
            self.legal = None

        def act_unit(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.8

    bb = TeamBlackboard()
    bb.begin_turn(3)
    bb.interaction_trace.extend([
        {
            "turn": 3,
            "action": {
                "ctrl_type": "unit",
                "actor_id": 116,
                "action_name": "move West",
            },
        },
        {
            "turn": 3,
            "action": {
                "ctrl_type": "unit",
                "actor_id": 116,
                "action_name": "move North",
            },
        },
    ])
    policy = FirstLegalPolicy()
    info = {
        "available_actions": {
            "unit": {
                116: {
                    "move West": True,
                    "move East": True,
                }
            }
        }
    }
    observation = {"unit": {116: {"type_rule_name": "Explorer"}}}

    proposals = EngineerRole(policy=policy).propose(
        _ctx(info, observation, blackboard=bb)
    )

    assert policy.legal == ("move East",)
    assert proposals[0].action_name == "move East"
    assert bb.metrics["tensor.anti_same_turn_path.suppressed"] == 1.0


def test_engineer_policy_keeps_reused_move_when_no_unused_movement_exists():
    class FirstLegalPolicy:
        def __init__(self):
            self.legal = None

        def act_unit(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.8

    bb = TeamBlackboard()
    bb.begin_turn(3)
    bb.interaction_trace.extend([
        {
            "turn": 3,
            "action": {
                "ctrl_type": "unit",
                "actor_id": 116,
                "action_name": "move West",
            },
        },
        {
            "turn": 3,
            "action": {
                "ctrl_type": "unit",
                "actor_id": 116,
                "action_name": "move North",
            },
        },
    ])
    policy = FirstLegalPolicy()
    info = {
        "available_actions": {
            "unit": {
                116: {
                    "move West": True,
                    "move North": True,
                }
            }
        }
    }
    observation = {"unit": {116: {"type_rule_name": "Explorer"}}}

    proposals = EngineerRole(policy=policy).propose(
        _ctx(info, observation, blackboard=bb)
    )

    assert policy.legal == ("move West",)
    assert proposals[0].action_name == "move West"
    assert "tensor.anti_same_turn_path.suppressed" not in bb.metrics


def test_engineer_policy_suppresses_recent_tile_revisit_when_position_known():
    class FirstLegalPolicy:
        def __init__(self):
            self.legal = None

        def act_unit(self, ctx, actor_id, legal):
            self.legal = tuple(legal)
            return legal[0], 0.8

    bb = TeamBlackboard()
    bb.begin_turn(4)
    bb.interaction_trace.append({
        "turn": 3,
        "action": {
            "ctrl_type": "unit",
            "actor_id": 116,
            "action_name": "move North",
        },
        "actor_context": {
            "unit_position": {"x": 4, "y": 5},
        },
    })
    policy = FirstLegalPolicy()
    info = {
        "available_actions": {
            "unit": {
                116: {
                    "move West": True,
                    "move East": True,
                }
            }
        }
    }
    observation = {"unit": {116: {"type_rule_name": "Explorer", "x": 5, "y": 5}}}

    proposals = EngineerRole(policy=policy).propose(
        _ctx(info, observation, blackboard=bb)
    )

    assert policy.legal == ("move East",)
    assert proposals[0].action_name == "move East"
    assert bb.metrics["tensor.anti_recent_tile_revisit.suppressed"] == 1.0


def test_engineer_policy_records_unit_position_for_future_spatial_memory():
    class FirstLegalPolicy:
        def act_unit(self, ctx, actor_id, legal):
            return legal[0], 0.8

    info = {
        "available_actions": {
            "unit": {
                116: {
                    "move North": True,
                    "move East": True,
                }
            }
        }
    }
    observation = {"unit": {116: {"type_rule_name": "Explorer", "x": [7], "y": [9]}}}

    proposals = EngineerRole(policy=FirstLegalPolicy()).propose(
        _ctx(info, observation)
    )

    assert proposals[0].extra["unit_position"] == {"x": 7, "y": 9}


def test_civteam_trace_records_unit_position_for_spatial_memory():
    class FirstLegalPolicy:
        def act_unit(self, ctx, actor_id, legal):
            return legal[0], 0.8

    info = {
        "turn": 1,
        "available_actions": {
            "unit": {
                116: {
                    "move North": True,
                    "move East": True,
                }
            }
        },
    }
    observation = {"unit": {116: {"type_rule_name": "Explorer", "x": 7, "y": 9}}}
    team = CivTeam(engineer_policy=FirstLegalPolicy())

    assert team.act(observation, info) == ("unit", 116, "move North")

    trace = team.blackboard.interaction_trace[-1]
    assert trace["actor_context"]["unit_position"] == {"x": 7, "y": 9}


def test_diplomat_llm_choice_is_marked_as_llm_source():
    class FakeDiplomatLLM:
        def choose_dipl(self, ctx, ctrl_type, actor_id, legal):
            return "add_clause_Peace_1_0_1"

    info = {
        "available_actions": {
            "dipl": {
                1: {
                    "add_clause_Peace_1_0_1": True,
                    "remove_clause_Peace_1_0_1": True,
                }
            }
        }
    }

    proposals = DiplomatRole(llm=FakeDiplomatLLM()).propose(_ctx(info))

    assert len(proposals) == 1
    assert proposals[0].action_name == "add_clause_Peace_1_0_1"
    assert proposals[0].extra["source"] == DecisionSource.LLM


def test_science_invalid_llm_choice_falls_back_to_heuristic_source():
    class BadScienceLLM:
        def choose_tech(self, ctx, legal):
            return "Future Tech"

    bb = TeamBlackboard()
    bb.goals.tech_focus = ["Pottery"]
    info = {
        "available_actions": {
            "tech": {
                0: {
                    "Pottery": True,
                    "Bronze Working": True,
                }
            }
        }
    }

    proposals = ScienceRole(llm=BadScienceLLM()).propose(_ctx(info, blackboard=bb))

    assert len(proposals) == 1
    assert proposals[0].action_name == "Pottery"
    assert proposals[0].extra["source"] == DecisionSource.HEURISTIC
    assert "science LLM invalid action" in bb.recent_events[-1]
    assert bb.metrics["fallback.invalid_llm"] == 1.0


def test_science_filters_current_research_before_choice():
    bb = TeamBlackboard()
    bb.goals.tech_focus = ["Pottery", "Alphabet"]
    info = {
        "player": {"researching": 63},
        "available_actions": {
            "tech": {
                "cur_player": {
                    "research tech Pottery 63": True,
                    "research tech Alphabet 2": True,
                }
            }
        },
    }

    proposals = ScienceRole().propose(_ctx(info, blackboard=bb))

    assert len(proposals) == 1
    assert proposals[0].action_name == "research tech Alphabet 2"
    assert bb.metrics["science.current_research.filtered"] == 1.0


def test_science_abstains_when_only_current_research_is_legal():
    bb = TeamBlackboard()
    info = {
        "player": {"researching": 63},
        "available_actions": {
            "tech": {
                "cur_player": {
                    "research tech Pottery 63": True,
                }
            }
        },
    }

    proposals = ScienceRole().propose(_ctx(info, blackboard=bb))

    assert proposals == []
    assert bb.metrics["science.current_research.filtered"] == 1.0
    assert bb.metrics["science.current_research.skipped"] == 1.0
    assert "science abstained" in bb.recent_events[-1]


def test_science_holds_research_selected_by_team():
    class BadSwitchingScienceLLM:
        def choose_tech(self, ctx, legal):
            return "research tech Bronze_Working 9"

    bb = TeamBlackboard()
    bb.begin_turn(4)
    bb.interaction_trace.append({
        "turn": 3,
        "role": "science",
        "action": {
            "ctrl_type": "tech",
            "actor_id": "cur_player",
            "action_name": "research tech Pottery 63",
        },
    })
    info = {
        "player": {"researching": 63},
        "available_actions": {
            "tech": {
                "cur_player": {
                    "research tech Pottery 63": True,
                    "research tech Bronze_Working 9": True,
                }
            }
        },
    }

    proposals = ScienceRole(llm=BadSwitchingScienceLLM()).propose(
        _ctx(info, blackboard=bb)
    )

    assert proposals == []
    assert bb.metrics["science.current_research.held"] == 1.0
    assert "science held current research" in bb.recent_events[-1]


def test_science_can_switch_default_research_not_selected_by_team():
    class BronzeScienceLLM:
        def choose_tech(self, ctx, legal):
            return "research tech Bronze_Working 9"

    bb = TeamBlackboard()
    bb.begin_turn(1)
    info = {
        "player": {"researching": 63},
        "available_actions": {
            "tech": {
                "cur_player": {
                    "research tech Pottery 63": True,
                    "research tech Bronze_Working 9": True,
                }
            }
        },
    }

    proposals = ScienceRole(llm=BronzeScienceLLM()).propose(
        _ctx(info, blackboard=bb)
    )

    assert len(proposals) == 1
    assert proposals[0].action_name == "research tech Bronze_Working 9"
    assert proposals[0].extra["source"] == DecisionSource.LLM


def test_civteam_trace_records_tensor_source_and_legal_proof():
    class FakeGovernorPolicy:
        def act_city(self, ctx, city_id, legal):
            return "produce Settlers", 0.9

    info = {
        "turn": 1,
        "available_actions": {
            "city": {
                121: {
                    "produce Settlers": True,
                    "produce Granary": True,
                }
            }
        },
    }

    team = CivTeam(governor_policy=FakeGovernorPolicy())

    action = team.act({}, info)
    snap = team.snapshot()

    assert action == ("city", 121, "produce Settlers")
    assert "governor[tensor_policy]" in snap["events"][-1]
    assert snap["metrics"]["source_action.tensor_policy"] == 1.0
    assert snap["metrics"]["goal_source.heuristic"] == 1.0
    assert snap["trace"][-1]["action_tuple"] == ["city", 121, "produce Settlers"]
    assert snap["trace"][-1]["legal_actions"] == [
        "produce Settlers",
        "produce Granary",
    ]

    summary = {"type": "summary", "snapshot": snap}
    result = validate_trace_records(
        team.blackboard.interaction_trace + [summary],
        expect_sources=[DecisionSource.TENSOR_POLICY],
        expect_goal_sources=[DecisionSource.HEURISTIC],
    )

    assert result["ok"] is True


def test_civteam_trace_records_tensor_actor_context_without_action_rules():
    class FakeEngineerPolicy:
        def act_unit(self, ctx, actor_id, legal):
            return "build city", 0.9

    info = {
        "turn": 1,
        "available_actions": {
            "unit": {
                100: {
                    "build city": True,
                    "move North": True,
                }
            }
        },
    }
    observation = {
        "unit": {
            100: {
                "type_rule_name": "Settlers",
                "x": 7,
                "y": 9,
            },
        },
    }

    team = CivTeam(engineer_policy=FakeEngineerPolicy())

    assert team.act(observation, info) == ("unit", 100, "build city")
    trace = team.blackboard.interaction_trace[-1]
    assert trace["source"] == DecisionSource.TENSOR_POLICY
    assert trace["actor_context"]["actor_kind"] == "unit"
    assert trace["actor_context"]["actor_id"] == 100
    assert trace["actor_context"]["unit_name"] == "settlers"
    assert trace["actor_context"]["unit_position"] == {"x": 7, "y": 9}
    assert trace["actor_context"]["target_position"] == {"x": 7, "y": 9}
    assert trace["actor_context"]["at_target_site"] is True
    assert trace["actor_context"]["in_flight_settlers"] == 1
    assert trace["actor_context"]["tensor_agent"] == "settlement_executor"
    assert trace["actor_context"]["tensor_jurisdiction"] == "settlers and city founding"
    assert trace["actor_context"]["tensor_tasks"][0]["tensor_agent"] == "settlement_executor"


def test_trace_actor_context_records_route_and_repair_evidence():
    bb = TeamBlackboard()
    route_eval = {
        "recommended_action": "move NorthWest",
        "score": 0.382,
        "report": {"mode": "fallback_momentum_no_known_site"},
    }
    repair = {
        "original_action": "move West",
        "repaired_action": "move NorthWest",
        "selected_task_fit": 0.30,
        "best_task_fit": 0.382,
    }

    trace = bb.record_interaction(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=132,
        action_name="move NorthWest",
        source=DecisionSource.TENSOR_POLICY,
        score=0.72,
        urgency=0.2,
        proposal_count=1,
        reason="route_alignment_repair",
        legal_actions=["move West", "move NorthWest"],
        proposal_extra={
            "unit_name": "settlers",
            "unit_position": {"x": 4, "y": 36},
            "tensor_agent": "settlement_executor",
            "settlement_route_evaluation": route_eval,
            "route_alignment_repair": repair,
        },
    )

    actor = trace["actor_context"]
    assert actor["settlement_route_evaluation"] == route_eval
    assert actor["route_alignment_repair"] == repair


def test_civteam_suppresses_heuristic_env_proposals_for_model_only_runs():
    info = {
        "turn": 1,
        "available_actions": {
            "city": {
                121: {
                    "produce Settlers": True,
                    "produce Granary": True,
                }
            }
        },
    }

    team = CivTeam(allowed_action_sources={DecisionSource.TENSOR_POLICY})

    assert team.act({}, info) is None
    metrics = team.snapshot()["metrics"]
    assert metrics["proposal.suppressed_source.heuristic"] >= 1.0
    assert "proposal.filtered_source.heuristic" not in metrics
    assert "source_action.heuristic" not in metrics


def test_civteam_fake_llm_goal_and_action_sources_are_visible():
    class FakeStrategist:
        def plan(self, ctx):
            return GoalVector(
                expansion_weight=0.1,
                military_weight=0.1,
                tech_weight=0.1,
                diplomacy_weight=0.7,
                notes="fake diplomatic push",
            )

    class FakeDiplomatLLM:
        def choose_dipl(self, ctx, ctrl_type, actor_id, legal):
            return "add_clause_Peace_1_0_1"

    info = {
        "turn": 2,
        "available_actions": {
            "dipl": {
                1: {
                    "add_clause_Peace_1_0_1": True,
                    "remove_clause_Peace_1_0_1": True,
                }
            }
        },
    }

    team = CivTeam(
        strategist_llm=FakeStrategist(),
        diplomat_llm=FakeDiplomatLLM(),
        strategist_replan_every=1,
    )

    action = team.act({}, info)
    metrics = team.snapshot()["metrics"]

    assert action == ("dipl", 1, "add_clause_Peace_1_0_1")
    assert metrics["goal_source.llm"] == 1.0
    assert metrics["source_action.llm"] == 1.0
    assert team.blackboard.interaction_trace[-1]["source"] == DecisionSource.LLM


def test_smoke_validator_rejects_illegal_or_unattributed_actions():
    bad_record = {
        "type": "action",
        "turn": 1,
        "role": "governor",
        "source": "unknown",
        "goal": {
            "expansion": 0.25,
            "military": 0.25,
            "tech": 0.25,
            "diplomacy": 0.25,
        },
        "action": {
            "ctrl_type": "city",
            "actor_id": 121,
            "action_name": "produce Settlers",
        },
        "action_tuple": ["city", 121, "produce Settlers"],
        "legal_actions": ["produce Granary"],
    }

    with pytest.raises(AssertionError):
        validate_trace_records([bad_record])
