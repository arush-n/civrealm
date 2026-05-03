from civrealm.civ_team.envs.civ_arena import (
    MultiCivArenaEnv,
    ScriptedArenaCivAgent,
    make_arena_scenario,
)
from civrealm.civ_team.envs.civ_arena_training import (
    ArenaCivTrainingEnv,
    ArenaRoleTrainingEnv,
)
from civrealm.civ_team.envs.quests import evaluate_arena_quest, quest_action_proxy
from civrealm.civ_team.validation.workflow_learning import run_learning_probe
from civrealm.civ_team.validation.workflow_scenarios import _arena_metrics


def _rollout(style):
    env = MultiCivArenaEnv(make_arena_scenario("settler_race", max_turns=10))
    observations, _info = env.reset()
    first = observations[0]
    trace = env.rollout({
        0: ScriptedArenaCivAgent(style, source=f"quest_test:{style}"),
        1: ScriptedArenaCivAgent("balanced", source="quest_test:balanced"),
    }, max_turns=10)
    return trace, _arena_metrics(env, trace), first


def test_peaceful_expansion_quest_rewards_settlement_over_conquest():
    expansion_trace, expansion_metrics, expansion_first = _rollout("expansion")
    military_trace, military_metrics, military_first = _rollout("military")

    expansion = evaluate_arena_quest(
        expansion_metrics,
        expansion_trace,
        expansion_first,
        objective_id="peaceful_expansion",
    )
    military = evaluate_arena_quest(
        military_metrics,
        military_trace,
        military_first,
        objective_id="peaceful_expansion",
    )

    assert military["components"]["raw_score_delta"] > expansion["components"]["raw_score_delta"]
    assert expansion["reward"] > military["reward"]
    assert expansion["components"]["settle_city_events"] > military["components"]["settle_city_events"]
    assert military["components"]["aggressive_military_events"] > 0


def test_learning_probe_uses_quest_reward_as_memory_signal():
    report = run_learning_probe(
        scenario_id="settler_race",
        opponent_style="balanced",
        objective_id="peaceful_expansion",
        episodes=6,
        turns=10,
    )

    assert report["ok"] is True
    assert report["objective_id"] == "peaceful_expansion"
    assert report["post_training_style"] == "expansion"
    assert report["checks"]["quest_reward_recorded"] is True
    assert all(
        row["metrics"]["quest"]["objective_id"] == "peaceful_expansion"
        for row in report["episode_reports"]
    )


def test_arena_training_envs_apply_objective_shaping():
    role_env = ArenaRoleTrainingEnv(
        role="engineer",
        scenario_id="settler_race",
        objective_id="peaceful_expansion",
        max_turns=3,
    )
    _obs, info = role_env.reset()
    settle_index = next(
        i for i, action in enumerate(info["legal_actions"])
        if action["kind"] == "settle_city"
    )
    _obs, reward, _terminated, _truncated, info = role_env.step(settle_index)

    assert info["objective_id"] == "peaceful_expansion"
    assert reward > 0.4

    brain_env = ArenaCivTrainingEnv(
        scenario_id="settler_race",
        objective_id="peaceful_expansion",
        max_turns=3,
    )
    _obs, info = brain_env.reset()
    _obs, reward, _terminated, _truncated, info = brain_env.step(
        info["strategy_styles"].index("expansion")
    )

    assert info["objective_id"] == "peaceful_expansion"
    assert reward > 0.0


def test_quest_action_proxy_prefers_expansion_actions_without_runtime_control():
    settler_score = quest_action_proxy(
        "peaceful_expansion",
        "city",
        "produce Settlers",
    )
    barracks_score = quest_action_proxy(
        "peaceful_expansion",
        "city",
        "produce Barracks",
    )
    defense_score = quest_action_proxy(
        "peaceful_expansion",
        "city",
        "produce Barracks",
        strategic_flags={"need_defense": True},
    )
    threatened_settler_score = quest_action_proxy(
        "peaceful_expansion",
        "city",
        "produce Settlers",
        strategic_flags={"need_defense": True},
    )

    assert settler_score > barracks_score
    assert defense_score > barracks_score
    assert defense_score > threatened_settler_score


def test_quest_action_proxy_keeps_settlers_moving_instead_of_improving_land():
    move_score = quest_action_proxy(
        "peaceful_expansion",
        "unit",
        "move NorthWest",
        actor_context={"unit_name": "settlers"},
    )
    improve_score = quest_action_proxy(
        "peaceful_expansion",
        "unit",
        "cultivate",
        actor_context={"unit_name": "settlers"},
    )
    worker_improve_score = quest_action_proxy(
        "peaceful_expansion",
        "unit",
        "cultivate",
        actor_context={"unit_name": "workers"},
    )

    assert move_score > improve_score
    assert worker_improve_score > improve_score


def test_quest_action_proxy_reads_unit_type_for_synthetic_teacher_surfaces():
    move_score = quest_action_proxy(
        "fourth_city_first_wonder",
        "unit",
        "move NorthWest",
        actor_context={"unit_type": "Settlers", "city_count": 3},
    )
    improve_score = quest_action_proxy(
        "fourth_city_first_wonder",
        "unit",
        "plant",
        actor_context={"unit_type": "Settlers", "city_count": 3},
    )

    assert move_score > improve_score


def test_quest_action_proxy_preserves_active_worker_orders_and_avoids_coinage():
    keep_score = quest_action_proxy(
        "peaceful_expansion",
        "unit",
        "keep activity",
        actor_context={"unit_name": "workers"},
        legal_actions=["keep activity", "cancel order", "cultivate"],
    )
    restart_score = quest_action_proxy(
        "peaceful_expansion",
        "unit",
        "cultivate",
        actor_context={"unit_name": "workers"},
        legal_actions=["keep activity", "cancel order", "cultivate"],
    )
    coinage_score = quest_action_proxy(
        "peaceful_expansion",
        "city",
        "produce Coinage",
    )
    barracks_score = quest_action_proxy(
        "peaceful_expansion",
        "city",
        "produce Barracks",
    )

    assert keep_score > restart_score
    assert barracks_score > coinage_score


def test_stage2_quest_action_proxy_switches_from_fourth_city_to_wonder_after_floor():
    pre_floor_settler = quest_action_proxy(
        "fourth_city_first_wonder",
        "city",
        "produce Settlers",
        actor_context={"city_count": 3},
    )
    pre_floor_wonder = quest_action_proxy(
        "fourth_city_first_wonder",
        "city",
        "produce Pyramids",
        actor_context={"city_count": 3},
    )
    post_floor_wonder = quest_action_proxy(
        "fourth_city_first_wonder",
        "city",
        "produce Pyramids",
        actor_context={"city_count": 4},
    )
    post_floor_settler = quest_action_proxy(
        "fourth_city_first_wonder",
        "city",
        "produce Settlers",
        actor_context={"city_count": 4},
    )
    threatened_barracks = quest_action_proxy(
        "fourth_city_first_wonder",
        "city",
        "produce Barracks",
        actor_context={"city_count": 4},
        strategic_flags={"need_defense": True},
    )
    coinage = quest_action_proxy(
        "fourth_city_first_wonder",
        "city",
        "produce Coinage",
        actor_context={"city_count": 3},
    )
    warriors = quest_action_proxy(
        "fourth_city_first_wonder",
        "city",
        "produce Warriors",
        actor_context={"city_count": 3},
    )

    assert pre_floor_settler > pre_floor_wonder
    assert post_floor_wonder > post_floor_settler
    assert threatened_barracks > post_floor_wonder
    assert warriors > coinage
