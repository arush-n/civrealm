import json

from civrealm.civ_team.envs.hierarchical_training_env import FixedCommandBrain
from civrealm.civ_team.nn.command_policy import (
    CommandConditionedExecutorPolicy,
)
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.train.hierarchical_distill import (
    HierarchicalDistillConfig,
    train_executor_prior,
)
from civrealm.civ_team.train.hierarchy import (
    ACTION_CATEGORY_ORDER,
    EXECUTOR_FEATURE_NAMES,
    BrainCommand,
    action_category,
    command_action_alignment,
    command_from_record,
    executor_features_from_record,
    hierarchy_summary,
    records_to_commanded_examples,
)


def _record(source="tensor_policy", role="governor", action_name="produce Settlers"):
    return {
        "type": "action",
        "turn": 3,
        "role": role,
        "source": source,
        "score": 0.8,
        "urgency": 0.1,
        "proposal_count": 4,
        "goal": {
            "expansion": 0.65,
            "military": 0.1,
            "tech": 0.15,
            "diplomacy": 0.1,
            "tech_focus": ["Trade"],
            "build_focus": ["Settlers", "Granary"],
            "notes": "expand with workers and settlers",
        },
        "fronts": {"max_threat": 0.0, "mean_trust": 0.5},
        "strategic_flags": {"need_defense": False, "need_diplomacy": False},
        "action": {
            "ctrl_type": "city",
            "actor_id": 121,
            "action_name": action_name,
        },
        "legal_actions": ["produce Settlers", "produce Granary", "produce Warriors"],
    }


def test_hierarchy_dataset_separates_brain_command_from_executor_action():
    record = _record()

    command = command_from_record(record)
    examples = records_to_commanded_examples([record])
    summary = hierarchy_summary([record])

    assert command.goal["expansion"] == 0.65
    assert examples[0].source == "tensor_policy"
    assert examples[0].action_category == "city_growth"
    assert examples[0].alignment_score >= 0.6
    assert len(examples[0].executor_features) == len(EXECUTOR_FEATURE_NAMES)
    assert summary["sources"]["tensor_policy"] == 1


def test_command_alignment_prefers_actions_matching_llm_goal():
    command = command_from_record(_record())

    assert action_category("unit", "build city") == "settlement"
    assert command_action_alignment(command, "settlement") > command_action_alignment(
        command, "city_military"
    )
    assert "diplomacy" in ACTION_CATEGORY_ORDER


def test_command_alignment_prioritizes_defense_when_threat_is_active():
    record = _record()
    record["goal"] = {
        **record["goal"],
        "expansion": 0.58,
        "military": 0.55,
        "build_focus": ["Warriors", "Barracks", "City Walls"],
    }
    record["fronts"] = {"max_threat": 0.55, "mean_trust": 0.2}
    record["strategic_flags"] = {"need_defense": True}
    command = command_from_record(record)

    assert command_action_alignment(command, "city_military") > command_action_alignment(
        command, "city_growth"
    )


def test_executor_features_include_environment_directive_semantics():
    record = {
        **_record("heuristic", "engineer", "build city"),
        "action": {
            "ctrl_type": "unit",
            "actor_id": 7,
            "action_name": "build city",
        },
        "environment_frame": {
            "pressures": {"expansion": 0.9, "defense": 0.1},
            "affordances": {"can_found_city": True, "can_improve_land": True},
            "tensor_directives": {
                "engineer": ["found_city_if_legal", "connect_cities"],
            },
        },
        "government_context": {
            "purpose": "settlement planner orders frontier expansion and city founding",
            "pressures": {"expansion": 0.8, "defense": 0.2},
            "legal_action_summary": {"ctrl_types": ["unit"]},
        },
        "agent_state": {
            "context_digest": "abc",
            "delegation": {"mode": "process_self"},
            "counters": {"contexts_seen": 2, "actions_selected": 1},
            "memory_refs": ["m1"],
        },
        "office_persona": {
            "risk_tolerance": 0.65,
            "legitimacy": 0.75,
            "loyalty_to_identity": 0.85,
            "age": 44,
            "tenure": 3,
        },
        "reason": "settler teacher settlers",
        "actor_context": {"actor_kind": "unit", "unit_name": "Settlers"},
    }
    command = command_from_record(record)
    features = executor_features_from_record(record, command)
    named = dict(zip(EXECUTOR_FEATURE_NAMES, features))

    assert named["frame.pressure.expansion"] == 0.9
    assert named["frame.affordance.can_found_city"] == 1.0
    assert named["agent_state.has_context"] == 1.0
    assert named["agent_state.process_self"] == 1.0
    assert named["agent_context.pressure.expansion"] == 0.8
    assert named["persona.risk_tolerance"] == 0.65
    assert named["persona.legitimacy"] == 0.75
    assert named["command.semantic.expansion"] == 1.0
    assert named["command.semantic.infrastructure"] == 1.0
    assert named["actor.has_identity"] == 1.0
    assert named["actor.unit.settler"] == 1.0
    assert named["action.is_settlement"] == 1.0
    assert named["action.matches_tensor_directive"] == 1.0


def test_executor_features_use_unit_type_for_synthetic_unit_surfaces():
    record = {
        **_record("teacher", "engineer", "plant"),
        "action": {
            "ctrl_type": "unit",
            "actor_id": 17,
            "action_name": "plant",
        },
        "legal_actions": ["build city", "move NorthWest", "plant", "fortify"],
        "goal": {
            "expansion": 0.66,
            "military": 0.12,
            "tech": 0.12,
            "diplomacy": 0.10,
            "build_focus": ["Settlers", "Workers"],
        },
        "environment_frame": {
            "pressures": {"expansion": 0.8, "defense": 0.1},
            "affordances": {"can_found_city": True},
            "tensor_directives": {
                "engineer": ["settle_fourth_city", "avoid_worker_jobs_for_settlers"],
            },
        },
        "actor_context": {
            "actor_kind": "unit",
            "unit_type": "Settlers",
            "city_count": 3,
        },
    }
    command = command_from_record(record)
    features = executor_features_from_record(record, command)
    named = dict(zip(EXECUTOR_FEATURE_NAMES, features))

    assert named["actor.unit.settler"] == 1.0
    assert named["action.is_worker_improvement"] == 1.0
    assert named["action.is_potentially_wasteful"] == 1.0


def test_settle_directive_marks_frontier_move_as_matching_tensor_order():
    record = {
        **_record("teacher", "engineer", "move NorthWest"),
        "action": {
            "ctrl_type": "unit",
            "actor_id": 18,
            "action_name": "move NorthWest",
        },
        "legal_actions": ["move NorthWest", "move South", "plant", "fortify"],
        "environment_frame": {
            "pressures": {"expansion": 0.8, "defense": 0.1},
            "tensor_directives": {"engineer": ["settle_fourth_city"]},
        },
        "actor_context": {
            "actor_kind": "unit",
            "unit_type": "Settlers",
            "city_count": 3,
        },
    }
    command = command_from_record(record)
    features = executor_features_from_record(record, command)
    named = dict(zip(EXECUTOR_FEATURE_NAMES, features))

    assert named["action.matches_tensor_directive"] == 1.0


def test_growth_incubation_features_do_not_treat_coinage_as_aligned():
    record = {
        **_record("teacher", "governor", "produce Coinage"),
        "legal_actions": ["produce Warriors", "produce Coinage"],
        "environment_frame": {
            "pressures": {"expansion": 0.8, "defense": 0.0},
            "affordances": {"can_choose_production": True},
            "tensor_directives": {
                "governor": ["growth_incubation", "low_commitment", "avoid_coinage"],
            },
        },
        "actor_context": {
            "actor_kind": "city",
            "size": 1,
            "growth_blocked": True,
            "growth_block_reason": "size_1_population_cost",
            "city_plan": {
                "focus": "growth_incubation",
                "keywords": ["growth", "food", "low commitment"],
            },
        },
    }
    command = command_from_record(record)
    features = executor_features_from_record(record, command)
    named = dict(zip(EXECUTOR_FEATURE_NAMES, features))

    assert named["action.matches_tensor_directive"] == 0.0
    assert named["action.is_potentially_wasteful"] == 1.0


def test_growth_incubation_features_allow_low_commitment_defender():
    record = {
        **_record("teacher", "governor", "produce Warriors"),
        "legal_actions": ["produce Warriors", "produce Coinage"],
        "environment_frame": {
            "pressures": {"expansion": 0.8, "defense": 0.0},
            "affordances": {"can_choose_production": True},
            "tensor_directives": {
                "governor": ["growth_incubation", "low_commitment", "avoid_coinage"],
            },
        },
        "actor_context": {
            "actor_kind": "city",
            "size": 1,
            "growth_blocked": True,
            "growth_block_reason": "size_1_population_cost",
            "city_plan": {
                "focus": "growth_incubation",
                "keywords": ["growth", "food", "low commitment"],
            },
        },
    }
    command = command_from_record(record)
    features = executor_features_from_record(record, command)
    named = dict(zip(EXECUTOR_FEATURE_NAMES, features))

    assert named["action.matches_tensor_directive"] == 1.0
    assert named["action.is_potentially_wasteful"] == 0.0


def test_fixed_command_brain_produces_goal_vector_for_training_env():
    command = BrainCommand(
        turn=1,
        source="llm",
        goal={
            "expansion": 0.7,
            "military": 0.1,
            "tech": 0.1,
            "diplomacy": 0.1,
            "build_focus": ["Settlers"],
        },
        fronts={},
        strategic_flags={},
    )
    ctx = RoleContext({}, {"turn": 1}, TeamBlackboard(civ_id=0), set())

    goal = FixedCommandBrain(command).plan(ctx)

    assert goal.expansion_weight > goal.military_weight
    assert goal.build_focus == ["Settlers"]


def test_command_conditioned_executor_policy_scores_legal_actions():
    command = command_from_record(_record())
    policy = CommandConditionedExecutorPolicy()

    action, score = policy.act(
        command,
        role="governor",
        ctrl_type="city",
        actor_id=121,
        legal=["produce Settlers", "produce Warriors"],
    )

    assert action in {"produce Settlers", "produce Warriors"}
    assert 0.0 <= score <= 1.0


def test_hierarchical_distill_trains_from_trace_without_env_compute(tmp_path):
    path = tmp_path / "trace.jsonl"
    rows = [
        _record("tensor_policy", "governor", "produce Settlers"),
        _record("heuristic", "engineer", "build city"),
        _record("llm", "science", "set tech goal Trade 84"),
    ]
    path.write_text(
        "\n".join(json.dumps(row) for row in rows),
        encoding="utf-8",
    )

    report = train_executor_prior(
        [path],
        HierarchicalDistillConfig(epochs=1, batch_size=2),
    )

    assert report["examples"] == 3.0
    assert report["epochs"] == 1.0
    assert report["alignment_mae"] >= 0.0
