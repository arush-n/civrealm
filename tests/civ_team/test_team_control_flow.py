from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team import CivTeam
from civrealm.civ_team.coordinator import Coordinator
from civrealm.civ_team.interaction import DecisionSource
from civrealm.civ_team.roles.base import BaseRole, RoleContext
from civrealm.civ_team.roles.diplomat import DiplomatRole
from civrealm.civ_team.roles.economy import EconomyRole
from civrealm.civ_team.roles.utility import UtilityRole


class EchoRole(BaseRole):
    name = "utility"

    def propose(self, ctx):
        proposals = []
        for ctrl_type, actors in (ctx.info.get("available_actions") or {}).items():
            for actor_id in actors:
                if (ctrl_type, actor_id) in ctx.already_planned_actors:
                    continue
                proposals.append(Proposal(
                    role_name=self.name,
                    ctrl_type=ctrl_type,
                    actor_id=actor_id,
                    action_name="noop",
                ))
        return proposals


def _ctx(info, observation=None, blackboard=None):
    return RoleContext(
        observation=observation or {},
        info=info,
        blackboard=blackboard or TeamBlackboard(),
        already_planned_actors=set(),
    )


def test_blackboard_tracks_sticky_actions_per_turn():
    bb = TeamBlackboard()
    bb.begin_turn(1)

    bb.remember_action("city", 121, "produce Barracks")
    bb.remember_action("unit", 99, "move North")
    bb.remember_action("unit", 100, "build road")

    assert ("city", 121) in bb.completed_actors_this_turn
    assert ("unit", 99) not in bb.completed_actors_this_turn
    assert ("unit", 100) in bb.completed_actors_this_turn

    bb.begin_turn(2)
    assert bb.completed_actors_this_turn == set()


def test_coordinator_skips_actors_completed_on_blackboard():
    bb = TeamBlackboard()
    bb.begin_turn(3)
    bb.remember_action("city", 121, "produce Barracks")
    info = {
        "available_actions": {
            "city": {121: {"produce Settlers": True}},
            "unit": {100: {"move North": True}},
        }
    }

    proposals = Coordinator([EchoRole()]).gather({}, info, bb)

    assert [(p.ctrl_type, p.actor_id) for p in proposals] == [("unit", 100)]


def test_diplomat_skips_chat_and_clause_removal_churn():
    info = {
        "available_actions": {
            "player": {"message": {"chat": True}},
            "dipl": {
                1: {
                    "remove_clause_Peace_1_0_1": True,
                    "add_clause_Peace_1_0_1": True,
                }
            },
        }
    }

    proposals = DiplomatRole().propose(_ctx(info))

    assert len(proposals) == 1
    assert proposals[0].ctrl_type == "dipl"
    assert proposals[0].action_name == "add_clause_Peace_1_0_1"


def test_diplomat_ignores_only_unsafe_diplomacy_actions():
    info = {
        "available_actions": {
            "dipl": {
                1: {
                    "remove_clause_Peace_1_0_1": True,
                    "declare_war_1": True,
                }
            },
        }
    }

    assert DiplomatRole().propose(_ctx(info)) == []


def test_economy_skips_current_rates_and_anarchy_fallback():
    observation = {
        "player": {
            0: {
                "government_name": "Despotism",
                "tax": 50,
                "luxury": 0,
                "science": 50,
            }
        }
    }
    info = {
        "my_player_id": 0,
        "available_actions": {
            "gov": {
                0: {
                    "change_gov_Anarchy": True,
                    "set_sci_lux_tax_50_0_50": True,
                }
            }
        },
    }

    assert EconomyRole().propose(_ctx(info, observation)) == []


def test_utility_skips_noisy_global_control_types():
    info = {
        "available_actions": {
            "player": {"message": {"chat": True}},
            "gov": {0: {"change_gov_Anarchy": True}},
            "dipl": {1: {"remove_clause_Peace_1_0_1": True}},
            "unit": {100: {"move North": True}},
        }
    }

    proposals = UtilityRole().propose(_ctx(info))

    assert len(proposals) == 1
    assert proposals[0].ctrl_type == "unit"
    assert proposals[0].action_name == "move North"


def test_civteam_defers_low_value_engineer_micro_under_city_output_pressure():
    team = CivTeam(strategist_replan_every=999)
    proposal = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=106,
        action_name="plant",
        score=0.9,
        urgency=0.05,
        reason="worker_infrastructure_executor policy workers",
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "worker_infrastructure_executor",
            "fusion": {
                "tags": {
                    "coordination_mode": "engineer_deferred_to_city_output",
                    "coordination_fourth_city_pressure": 0.9,
                },
            },
            "fusion_score": -0.42,
        },
    )

    class FakeCoordinator:
        def gather(self, *_args, **_kwargs):
            return [proposal]

    team.coordinator = FakeCoordinator()
    team.arbiter.fusion_scorer = None

    action = team.act(
        {},
        {
            "turn": 21,
            "available_actions": {
                "unit": {106: {"plant": True}},
            },
        },
    )

    assert action is None
    assert team.blackboard.metrics["deferred.low_value_unit_micro"] == 1.0
    assert team.blackboard.coordination_trace[-1]["kind"] == "deferred.low_value_unit_micro"


def test_civteam_defers_low_value_engineer_micro_from_blackboard_frame():
    team = CivTeam(strategist_replan_every=999)
    team.blackboard.environment_frame = {
        "facts": {"cities": 2, "target_city_floor": 4},
        "pressures": {"expansion": 0.42},
        "affordances": {"can_choose_production": True},
        "tensor_directives": {"governor": ["queue_fourth_settler_before_wonder"]},
    }
    team.blackboard.territory_plan = {"city_count": 3}
    proposal = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=108,
        action_name="move West",
        score=0.01,
        urgency=0.05,
        reason="recon_executor policy explorer",
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "recon_executor",
            "fusion": {
                "tags": {
                    "coordination_mode": "engineer_deferred_to_city_output",
                },
            },
            "fusion_score": -1.45,
        },
    )

    class FakeCoordinator:
        def gather(self, *_args, **_kwargs):
            return [proposal]

    team.coordinator = FakeCoordinator()
    team.arbiter.fusion_scorer = None

    action = team.act(
        {},
        {
            "turn": 22,
            "available_actions": {
                "unit": {108: {"move West": True}},
                "city": {135: {"produce Settlers": True}},
            },
        },
    )

    assert action is None
    latest = team.blackboard.coordination_trace[-1]
    assert latest["kind"] == "deferred.low_value_unit_micro"
    assert latest["data"]["blackboard_fourth_city_pressure"] == 0.9


def test_civteam_defers_engineer_micro_from_action_economy_plan():
    team = CivTeam(strategist_replan_every=999)
    team.blackboard.action_economy_plan = {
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
    proposal = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=106,
        action_name="cultivate",
        score=0.99,
        urgency=0.05,
        reason="worker_infrastructure_executor policy workers",
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "worker_infrastructure_executor",
            "fusion": {
                "tags": {
                    "coordination_mode": "engineer_territory_output",
                },
            },
            "fusion_score": 1.25,
        },
    )

    class FakeCoordinator:
        def gather(self, *_args, **_kwargs):
            return [proposal]

    team.coordinator = FakeCoordinator()
    team.arbiter.fusion_scorer = None

    action = team.act(
        {},
        {
            "turn": 23,
            "available_actions": {
                "unit": {106: {"cultivate": True}},
            },
        },
    )

    assert action is None
    latest = team.blackboard.coordination_trace[-1]
    assert latest["kind"] == "deferred.low_value_unit_micro"
    assert latest["data"]["action_economy_mode"] == "expansion_output_bottleneck"


def test_civteam_allows_worker_micro_while_fourth_city_queue_waits():
    team = CivTeam(strategist_replan_every=999)
    team.blackboard.action_economy_plan = {
        "mode": "expansion_output_bottleneck",
        "unit_micro_budget": 0,
        "pressure": 0.86,
        "defer_engineer_tensor_agents": ["recon_executor"],
        "exempt_engineer_tensor_agents": ["settlement_executor"],
        "reason": "queue wait",
        "evidence": {
            "city_count": 3,
            "target_city_floor": 4,
            "city_production_action_count": 0,
            "settlement_action_count": 0,
            "city_output_queue_wait": True,
        },
    }
    proposal = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=106,
        action_name="cultivate",
        score=0.99,
        urgency=0.05,
        reason="worker_infrastructure_executor policy workers",
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "worker_infrastructure_executor",
            "fusion": {
                "tags": {
                    "coordination_mode": "engineer_territory_output",
                },
            },
            "fusion_score": 1.25,
        },
    )

    class FakeCoordinator:
        def gather(self, *_args, **_kwargs):
            return [proposal]

    team.coordinator = FakeCoordinator()
    team.arbiter.fusion_scorer = None

    action = team.act(
        {},
        {
            "turn": 23,
            "available_actions": {
                "unit": {106: {"cultivate": True}},
            },
        },
    )

    assert action == ("unit", 106, "cultivate")
    assert "deferred.low_value_unit_micro" not in team.blackboard.metrics


def test_civteam_allows_repeated_deferred_micro_if_turn_does_not_advance():
    team = CivTeam(strategist_replan_every=999)
    team.blackboard.action_economy_plan = {
        "mode": "expansion_output_bottleneck",
        "unit_micro_budget": 0,
        "pressure": 0.86,
        "defer_engineer_tensor_agents": ["worker_infrastructure_executor"],
        "exempt_engineer_tensor_agents": ["settlement_executor"],
    }
    proposal = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=106,
        action_name="cultivate",
        score=0.99,
        urgency=0.05,
        reason="worker_infrastructure_executor policy workers",
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "worker_infrastructure_executor",
            "fusion_score": 1.25,
        },
    )

    class FakeCoordinator:
        def gather(self, *_args, **_kwargs):
            return [proposal]

    team.coordinator = FakeCoordinator()
    team.arbiter.fusion_scorer = None
    info = {
        "turn": 23,
        "available_actions": {
            "unit": {106: {"cultivate": True}},
        },
    }

    assert team.act({}, info) is None
    assert team.act({}, info) == ("unit", 106, "cultivate")


def test_civteam_does_not_defer_settlement_executor_from_action_economy_plan():
    team = CivTeam(strategist_replan_every=999)
    team.blackboard.action_economy_plan = {
        "mode": "expansion_output_bottleneck",
        "unit_micro_budget": 0,
        "pressure": 0.90,
        "defer_engineer_tensor_agents": [
            "worker_infrastructure_executor",
            "recon_executor",
        ],
        "exempt_engineer_tensor_agents": ["settlement_executor"],
    }
    proposal = Proposal(
        role_name="engineer",
        ctrl_type="unit",
        actor_id=132,
        action_name="build city",
        score=0.2,
        urgency=0.2,
        reason="settlement_executor policy city founding",
        extra={
            "source": DecisionSource.TENSOR_POLICY,
            "tensor_agent": "settlement_executor",
            "fusion_score": -0.5,
        },
    )

    class FakeCoordinator:
        def gather(self, *_args, **_kwargs):
            return [proposal]

    team.coordinator = FakeCoordinator()
    team.arbiter.fusion_scorer = None

    action = team.act(
        {},
        {
            "turn": 23,
            "available_actions": {
                "unit": {132: {"build city": True}},
            },
        },
    )

    assert action == ("unit", 132, "build city")
