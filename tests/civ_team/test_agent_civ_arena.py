import json
from pathlib import Path

from civrealm.civ_team.envs.civ_arena import (
    ROLE_AGENT_TYPES,
    ROLE_ORDER,
    MultiCivArenaEnv,
    ScriptedArenaCivAgent,
    make_arena_scenario,
    scenario_from_dict,
    scenario_to_dict,
)
from civrealm.civ_team.envs.civ_arena_training import (
    ArenaCivTrainingEnv,
    ArenaRoleTrainingEnv,
)


def test_arena_roles_cover_all_parts_of_the_game_with_clear_agent_types():
    assert set(ROLE_AGENT_TYPES) == set(ROLE_ORDER)
    assert ROLE_AGENT_TYPES["strategist"] == "llm"
    assert ROLE_AGENT_TYPES["diplomat"] == "llm"
    assert ROLE_AGENT_TYPES["governor"] == "tensor"
    assert ROLE_AGENT_TYPES["engineer"] == "tensor"
    assert ROLE_AGENT_TYPES["military"] == "tensor"
    assert ROLE_AGENT_TYPES["science"] == "llm"
    assert ROLE_AGENT_TYPES["economy"] == "tensor"


def test_multi_civ_arena_runs_agent_civ_duel_and_records_role_interactions():
    env = MultiCivArenaEnv(make_arena_scenario("balanced_duel", max_turns=5))
    trace = env.rollout({
        0: ScriptedArenaCivAgent("expansion", source="civ_a"),
        1: ScriptedArenaCivAgent("military", source="civ_b"),
    }, max_turns=5)

    assert len(trace) == 5
    assert set(trace[-1]["actions"]["0"][0]) >= {"role", "kind", "source"}
    assert set(trace[-1]["actions"]["0"][i]["role"] for i in range(7)) == set(ROLE_ORDER)
    assert set(trace[-1]["actions"]["1"][i]["role"] for i in range(7)) == set(ROLE_ORDER)

    events = [event for turn in trace for event in turn["events"]]
    assert any(event["kind"] == "diplomacy" for event in events)
    assert any(event["kind"] == "engineer" and event["action"] == "settle_city" for event in events)
    assert any(event["kind"] == "military" for event in events)
    assert trace[-1]["scores"][0] != trace[0]["scores"][0]


def test_arena_resolves_direct_border_war_and_changes_relations():
    env = MultiCivArenaEnv(make_arena_scenario("border_war", max_turns=3))
    obs, _info = env.reset()
    actions = {
        0: ScriptedArenaCivAgent("military").act(obs[0]),
        1: ScriptedArenaCivAgent("balanced").act(obs[1]),
    }
    _obs, rewards, _terminated, _truncated, info = env.step(actions)

    military_events = [e for e in info["events"] if e["kind"] == "military"]
    assert military_events
    assert info["relations"]["0:1"] < 0.0
    assert set(rewards) == {0, 1}


def test_arena_role_training_env_replaces_one_executor_role_action():
    env = ArenaRoleTrainingEnv(
        role="engineer",
        scenario_id="settler_race",
        teammate_style="balanced",
        opponent_style="balanced",
        max_turns=4,
    )
    obs, info = env.reset()
    settle_index = next(
        i for i, action in enumerate(info["legal_actions"])
        if action["kind"] == "settle_city"
    )

    next_obs, reward, _terminated, _truncated, info = env.step(settle_index)

    assert info["chosen_action"]["source"] == "learner"
    assert info["chosen_action"]["role"] == "engineer"
    assert next_obs["self"]["cities"] > obs["self"]["cities"]
    assert reward > 0.0
    assert set(info["role_coverage"][0]) == set(ROLE_ORDER)


def test_arena_civ_training_env_controls_brain_level_strategy():
    env = ArenaCivTrainingEnv(
        scenario_id="balanced_duel",
        opponent_style="balanced",
        max_turns=4,
    )
    _obs, info = env.reset()
    military_index = info["strategy_styles"].index("military")

    obs, _reward, _terminated, _truncated, info = env.step(military_index)

    assert info["chosen_strategy"] == "military"
    assert obs["self"]["strategy"]["military"] > obs["self"]["strategy"]["expansion"]
    assert set(info["role_coverage"][0]) == set(ROLE_ORDER)
    assert any(e["kind"] == "military" for e in info["events"])


def test_arena_training_envs_support_either_civ_as_controlled_agent():
    role_env = ArenaRoleTrainingEnv(
        role="diplomat",
        scenario_id="balanced_duel",
        controlled_civ=1,
        max_turns=3,
    )
    _obs, info = role_env.reset()
    trade_index = next(
        i for i, action in enumerate(info["legal_actions"])
        if action["kind"] == "trade"
    )
    _obs, reward, _terminated, _truncated, info = role_env.step(trade_index)

    assert info["chosen_action"]["source"] == "learner"
    assert set(info["role_coverage"][1]) == set(ROLE_ORDER)
    assert reward > -1.0

    brain_env = ArenaCivTrainingEnv(
        scenario_id="balanced_duel",
        controlled_civ=1,
        max_turns=3,
    )
    _obs, info = brain_env.reset()
    _obs, _reward, _terminated, _truncated, info = brain_env.step(
        info["strategy_styles"].index("diplomacy")
    )
    assert info["chosen_strategy"] == "diplomacy"
    assert set(info["role_coverage"][1]) == set(ROLE_ORDER)


def test_arena_scenarios_round_trip_as_small_poc_specs():
    scenario = make_arena_scenario("settler_race", max_turns=9)
    restored = scenario_from_dict(scenario_to_dict(scenario))

    assert restored.scenario_id == "settler_race"
    assert restored.max_turns == 9
    assert restored.civs[0].settlers == scenario.civs[0].settlers


def test_agent_civ_poc_specs_load_into_arena_envs():
    root = Path(__file__).resolve().parents[2]
    spec_dir = root / "proof_of_concepts" / "agent_civ_arenas"
    for path in sorted(spec_dir.glob("*.json")):
        scenario = scenario_from_dict(json.loads(path.read_text(encoding="utf-8")))
        env = MultiCivArenaEnv(scenario)
        obs, info = env.reset()
        assert set(obs) == {0, 1}
        assert info["scenario_id"] == scenario.scenario_id
