import json

from civrealm.civ_team import CivTeam
from civrealm.civ_team.architecture.information_flow import summarize_information_flow
from civrealm.civ_team.benchmarks.metrics import TeamMetrics, aggregate
from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.government.delegation import choose_subagents_for_agent
from civrealm.civ_team.government.orchestrator import build_government_plan
from civrealm.civ_team.government.review import (
    adjudicate_review,
    make_latent_request,
)
from civrealm.civ_team.llm.swarm_runtime import build_swarm_context
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.roles.advisors import MechanicsTutorAdvisor
from civrealm.civ_team.train.delegation import (
    build_delegation_examples,
    delegation_summary,
    LinearDelegationPolicy,
    train_linear_delegation_policy,
)


def _ctx(info=None, observation=None, blackboard=None):
    return RoleContext(
        observation=observation or _founding_obs(),
        info=info or _founding_info(),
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


def test_government_leader_routes_founding_turn_to_interior_cabinet():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(expansion_weight=0.75, tech_weight=0.15)

    plan = build_government_plan(_ctx(blackboard=bb))

    called = {call["subdepartment"] for call in plan["calls"]}
    assert plan["leader_title"] == "president"
    assert plan["regime_style"] == "frontier_cabinet"
    assert plan["political_structure"]["name"] == "frontier_cabinet"
    assert plan["agenda"] == "interior"
    assert {"settlement_planner", "city_plan"}.issubset(called)
    assert "settlement_planner" in plan["context_keys"]
    assert bb.government_plan["agenda"] == "interior"
    assert bb.government_plan["tensor_task_count"] >= 1
    assert "settlement_executor" in bb.government_plan["tensor_task_agents"]
    assert bb.tensor_task_board["kind"] == "civteam.tensor_task_board.v1"
    assert bb.government_contexts["settlement_planner"]["recipient"] == "settlement_planner"
    assert bb.government_contexts["settlement_planner"]["legal_action_summary"]["ctrl_types"] == ["city", "unit"]
    assert bb.government_contexts["settlement_planner"]["tensor_task_brief"]
    assert set(bb.government_contexts["settlement_planner"]["phase_state"]) == {
        "observe",
        "orient",
        "delegate",
        "execute",
    }
    settlement_state = bb.agent_states.get("settlement_planner")
    assert settlement_state["kind"] == "advisor"
    assert settlement_state["departments"] == ["interior"]
    assert settlement_state["phase_state_keys"] == ["delegate", "execute", "observe", "orient"]
    assert "raw_observation" in bb.government_contexts["settlement_planner"]["excluded_state"]
    assert bb.metrics["government.department.interior"] == 1.0
    assert bb.metrics["government.structure.frontier_cabinet"] == 1.0
    assert bb.metrics["tensor_task.settlement_executor"] >= 1.0
    assert bb.metrics["handoff.government_call"] >= 1.0


def test_llm_goal_changes_tensor_task_board_on_same_legal_surface():
    observation = {
        "city": {
            11: {"owner": 0, "size": 3},
            12: {"owner": 0, "size": 2},
            13: {"owner": 0, "size": 1},
        },
        "unit": {7: {"owner": 0, "type_name": "Warriors"}},
    }
    info = {
        "turn": 18,
        "my_player_id": 0,
        "available_actions": {
            "city": {11: {"produce Settlers": True, "produce Warriors": True}},
            "unit": {7: {"fortify": True, "move North": True}},
        },
    }
    expansion_bb = TeamBlackboard(civ_id=0)
    expansion_bb.goals = GoalVector(
        expansion_weight=0.85,
        military_weight=0.05,
        tech_weight=0.05,
        diplomacy_weight=0.05,
    )
    military_bb = TeamBlackboard(civ_id=0)
    military_bb.goals = GoalVector(
        expansion_weight=0.05,
        military_weight=0.85,
        tech_weight=0.05,
        diplomacy_weight=0.05,
    )

    build_government_plan(_ctx(info, observation, expansion_bb))
    build_government_plan(_ctx(info, observation, military_bb))

    expansion_agents = {
        task["tensor_agent"]
        for task in expansion_bb.tensor_task_board["tasks"]
    }
    military_agents = {
        task["tensor_agent"]
        for task in military_bb.tensor_task_board["tasks"]
    }
    expansion_categories = {
        category
        for task in expansion_bb.tensor_task_board["tasks"]
        for category in task["expected_action_categories"]
    }
    military_categories = {
        category
        for task in military_bb.tensor_task_board["tasks"]
        for category in task["expected_action_categories"]
    }

    assert {"settlement_executor", "city_growth_executor"}.issubset(expansion_agents)
    assert "field_defense_executor" not in expansion_agents
    assert {"field_defense_executor", "city_defense_executor"}.issubset(military_agents)
    assert "defense" in military_categories
    assert "settlement" in expansion_categories
    assert expansion_agents != military_agents


def test_government_leader_honors_council_directive_over_raw_expansion_pressure():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(
        expansion_weight=0.43,
        military_weight=0.25,
        tech_weight=0.12,
        diplomacy_weight=0.20,
    )
    bb.strategy_directive = {
        "council_decision": {
            "source": "council",
            "agenda_domain": "war",
            "proposal_id": "border_pressure",
            "doctrine": "military",
            "summary": "preserve defensive tempo without bypassing tensor executors",
            "executor_handoffs": [
                {"recipient": "military"},
                {"recipient": "governor"},
            ],
        }
    }

    plan = build_government_plan(_ctx(blackboard=bb))
    called = {call["subdepartment"] for call in plan["calls"]}
    tensor_agents = {
        task["tensor_agent"]
        for task in bb.tensor_task_board["tasks"]
    }

    assert plan["agenda"] == "defense"
    assert plan["doctrine"] == "military"
    assert plan["council_decision"]["agenda_domain"] == "war"
    assert {"threat_map", "defense_planner"}.issubset(called)
    assert "field_defense_executor" in tensor_agents


def test_mechanics_tutor_submits_latent_request_that_government_considers():
    bb = TeamBlackboard(civ_id=0)
    info = {
        "turn": 12,
        "my_player_id": 0,
        "available_actions": {
            "city": {11: {"produce Settlers": True}},
            "unit": {7: {"build road": True}},
        },
    }
    obs = {"city": {11: {"owner": 0, "size": 2}}, "unit": {7: {"owner": 0}}}

    report = MechanicsTutorAdvisor().report(_ctx(info, obs, bb))
    plan = build_government_plan(_ctx(info, obs, bb))

    called = {call["subdepartment"] for call in plan["calls"]}
    assert report["hints"]
    assert bb.latent_requests[-1]["request_type"] == "strategic_hint"
    assert plan["latent_requests"]
    assert {"settlement_planner", "city_plan"}.issubset(called)
    assert bb.metrics["government.latent_request.strategic_hint"] == 1.0


def test_government_authority_policy_changes_review_disposition():
    bb = TeamBlackboard(civ_id=0)
    request = make_latent_request(
        bb,
        sender="diplomacy_review",
        request_type="diplomacy_review",
        severity=0.75,
        confidence=0.90,
        subject={"action_name": "add clause ShareMap"},
        suggested_departments=["foreign_affairs"],
        suggested_subdepartments=["defense_planner"],
        reason="hostile concession",
    )

    bb.government_plan = {"political_structure": {"name": "foreign_ministry"}}
    foreign = adjudicate_review(
        bb, request, base_assessment="veto",
        reviewers=["diplomacy_review"], reason="foreign review",
    )
    bb.government_plan = {"political_structure": {"name": "frontier_cabinet"}}
    frontier = adjudicate_review(
        bb, request, base_assessment="veto",
        reviewers=["diplomacy_review"], reason="frontier review",
    )

    assert foreign["disposition"] == "veto"
    assert frontier["disposition"] in {"warn", "escalate"}
    assert bb.metrics["review.decision.veto"] == 1.0


def test_swarm_context_reads_government_plan_and_calls_selected_subagents():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(expansion_weight=0.8, military_weight=0.05)

    context = build_swarm_context(
        _ctx(blackboard=bb),
        "strategist",
        requested_tools=["government_plan", "tensor_task_board"],
    )

    assert context["government_plan"]["agenda"] == "interior"
    assert context["government_context"]["recipient"] == "strategist"
    assert context["delegation_plan"]["mode"] == "delegate"
    assert "settlement_planner" in context["subagents"]
    assert "settlement_planner" in context["subagent_outputs"]
    assert context["tools"]["government_plan"]["agenda"] == "interior"
    assert context["tools"]["government_plan"]["context_keys"]
    assert context["tools"]["tensor_task_board"]["visible_task_count"] >= 1
    assert bb.agent_states.get("strategist")["delegation"]["mode"] == "delegate"
    assert bb.agent_states.get("settlement_planner")["last_report"]["agent"] == "settlement_planner"
    assert bb.metrics["swarm.agent.strategist"] == 1.0


def test_agent_can_process_scoped_state_without_calling_subagents():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(expansion_weight=0.8, military_weight=0.05)
    build_government_plan(_ctx(blackboard=bb))

    plan = choose_subagents_for_agent(
        _ctx(blackboard=bb),
        "science",
        ["research_planner", "economy_planner"],
        bb.government_contexts.get("science", {}),
    )

    assert plan["mode"] == "process_self"
    assert plan["selected_subagents"] == []
    assert bb.government_delegations["science"]["mode"] == "process_self"
    assert bb.metrics["delegation.mode.process_self"] == 1.0


def test_learned_delegation_policy_can_override_rule_thresholds(tmp_path):
    policy = LinearDelegationPolicy(weights={"bias": -1.0}, threshold=0.0)
    policy_path = tmp_path / "delegation_policy.json"
    policy_path.write_text(json.dumps(policy.to_dict()), encoding="utf-8")
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(expansion_weight=0.8, military_weight=0.05)

    context = build_swarm_context(
        _ctx(blackboard=bb),
        "strategist",
        requested_tools=["government_plan"],
    )
    rules_plan = context["delegation_plan"]
    learned_plan = choose_subagents_for_agent(
        _ctx(blackboard=bb),
        "strategist",
        ["settlement_planner", "research_planner"],
        bb.government_contexts.get("strategist", {}),
        use_learned_policy=True,
        policy_path=policy_path,
    )

    assert rules_plan["mode"] == "delegate"
    assert learned_plan["mode"] == "process_self"
    assert learned_plan["policy"] == "learned"
    assert learned_plan["policy_path"].endswith("delegation_policy.json")
    assert bb.metrics["delegation.policy.learned"] == 1.0


def test_missing_learned_delegation_policy_falls_back_visibly(tmp_path):
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(expansion_weight=0.8, military_weight=0.05)
    build_government_plan(_ctx(blackboard=bb))

    plan = choose_subagents_for_agent(
        _ctx(blackboard=bb),
        "strategist",
        ["settlement_planner", "research_planner"],
        bb.government_contexts.get("strategist", {}),
        use_learned_policy=True,
        policy_path=tmp_path / "missing.json",
    )

    assert plan["policy"] == "rules_fallback_missing_learned"
    assert plan["mode"] == "delegate"
    assert bb.metrics["delegation.policy_fallback.missing_learned"] == 1.0


def test_civteam_trace_exposes_government_plan_to_validation_surface():
    team = CivTeam(civ_id=0)

    action = team.act(_founding_obs(), _founding_info())
    snap = team.snapshot()
    flow = summarize_information_flow(snap["trace"])

    assert action is not None
    assert snap["government_plan"]["agenda"] == "interior"
    assert snap["tensor_task_board"]["tasks"]
    assert "governor" in snap["government_context_keys"]
    assert snap["trace"][-1]["government_plan"]["agenda"] == "interior"
    assert snap["trace"][-1]["tensor_task_board"]["tasks"]
    assert snap["trace"][-1]["government_context"]["recipient"] == snap["trace"][-1]["role"]
    assert snap["trace"][-1]["agent_state"]["last_action"]["action_name"] == action[2]
    assert snap["agent_states"]["agents"]
    assert flow["counts"]["channels"]["government.plan"] >= 1
    assert flow["counts"]["channels"]["government.context"] >= 1


def test_agent_outcome_memory_updates_local_state_after_reward():
    team = CivTeam(civ_id=0)

    action = team.act(_founding_obs(), _founding_info())
    team.observe_reward(1.25, {"turn": 2})
    snap = team.snapshot()
    role = snap["trace"][-1]["role"]

    assert action is not None
    assert snap["metrics"][f"agent_outcome.{role}.improved"] == 1.0
    assert f"agent_outcomes.{role}" in snap["memory"]["namespace_owners"]
    assert any("agent_outcomes" in ref for ref in team.blackboard.agent_states.get(role)["memory_refs"])


def test_delegation_dataset_extracts_agent_routing_examples():
    record = {
        "type": "action",
        "turn": 1,
        "role": "strategist",
        "source": "llm",
        "score": 0.7,
        "urgency": 0.2,
        "government_delegation": {
            "mode": "delegate",
            "selected_subagents": ["settlement_planner"],
            "rejected_subagents": ["research_planner"],
            "phase": "founding",
        },
        "government_context": {
            "departments": ["interior"],
            "pressures": {"expansion": 0.8},
            "legal_action_summary": {"ctrl_types": ["unit", "city"]},
        },
        "agent_state": {"counters": {"contexts_seen": 1}},
        "action": {"ctrl_type": "city", "actor_id": 11, "action_name": "produce Settlers"},
    }

    examples = build_delegation_examples([record])
    summary = delegation_summary(examples)

    assert examples[0]["mode"] == "delegate"
    assert examples[0]["selected_subagents"] == ["settlement_planner"]
    assert summary["called_subagents"]["settlement_planner"] == 1


def test_delegation_dataset_extracts_summary_snapshot_routing_examples():
    record = {
        "type": "summary",
        "snapshot": {
            "turn": 4,
            "government_delegations": {
                "strategist": {
                    "turn": 1,
                    "mode": "delegate",
                    "selected_subagents": ["settlement_planner"],
                    "rejected_subagents": ["research_planner"],
                    "phase": "founding",
                    "policy": "learned",
                    "policy_score": 0.5,
                    "state_used": {
                        "departments": ["interior"],
                        "pressures": {"expansion": 1.0},
                        "legal_ctrl_types": ["unit"],
                    },
                }
            },
            "agent_states": {
                "states": [
                    {"name": "strategist", "counters": {"contexts_seen": 2}}
                ]
            },
        },
    }

    examples = build_delegation_examples([record])

    assert examples[0]["role"] == "strategist"
    assert examples[0]["mode"] == "delegate"
    assert examples[0]["pressures"]["expansion"] == 1.0
    assert examples[0]["agent_counters"]["contexts_seen"] == 2


def test_linear_delegation_policy_trains_from_examples():
    examples = [
        {
            "mode": "delegate",
            "phase": "founding",
            "pressures": {"expansion": 0.8},
            "legal_ctrl_types": ["unit", "city"],
            "agent_counters": {"contexts_seen": 1},
        },
        {
            "mode": "process_self",
            "phase": "consolidation",
            "pressures": {"expansion": 0.0, "science": 0.1},
            "legal_ctrl_types": [],
            "agent_counters": {"contexts_seen": 1, "actions_selected": 3},
        },
    ]

    report = train_linear_delegation_policy(examples, epochs=5, lr=0.2)
    policy = LinearDelegationPolicy.from_dict(report["policy"])

    assert report["examples"] == 2
    assert report["metrics"]["accuracy"] >= 0.5
    assert policy.predict_mode(examples[0]) == "delegate"


def test_benchmark_metrics_track_sources_and_fallbacks():
    metrics = TeamMetrics()
    metrics.note_team_snapshot({
        "goals": {},
        "metrics": {
            "role_action.governor": 2,
            "source_action.tensor_policy": 2,
            "fallback.invalid_llm": 1,
            "government.department.interior": 1,
            "delegation.mode.delegate": 1,
        },
    })
    report = aggregate([metrics])

    assert metrics.source_action_counts["tensor_policy"] == 2
    assert metrics.fallback_counts["fallback.invalid_llm"] == 1
    assert report["source_action_share"]["tensor_policy"] == 1.0
    assert report["fallback_per_action"] == 0.5
