import json
from collections import Counter

from civrealm.civ_team import CivTeam
from civrealm.civ_team.llm import (
    LLMBudgetConfig,
    OllamaDiplomat,
    OllamaScienceAdvisor,
    OllamaStrategist,
)
from civrealm.civ_team.runtime.observability.smoke_validator import validate_trace_records


class StaticJSONClient:
    def __init__(self, response):
        self.response = response
        self.messages = []

    def chat_json(self, messages):
        self.messages.append(messages)
        return self.response


class InspectingGovernorPolicy:
    def __init__(self):
        self.calls = []

    def act_city(self, ctx, actor_id, legal):
        self.calls.append({
            "actor_id": actor_id,
            "legal": list(legal),
            "goals": ctx.blackboard.goals.as_dict(),
            "city_plan": (ctx.blackboard.city_plans or {}).get(actor_id),
            "subagents": sorted((ctx.blackboard.subagent_reports or {}).keys()),
            "fronts": dict(ctx.blackboard.fronts),
        })
        for action in legal:
            if "Settlers" in action:
                return action, 0.92
        return legal[0], 0.75


class MockCivTeamEnv:
    """Deterministic Freeciv-shaped env for agent interaction contracts."""

    def __init__(self):
        self.turn = 1
        self.actions_seen = []
        self._done = False
        self.available_actions = {}
        self.observation = {}

    def reset(self):
        self.turn = 1
        self.actions_seen = []
        self._done = False
        self.observation = {
            "player": {
                0: {
                    "player_id": 0,
                    "government_name": "Despotism",
                    "tax": 40,
                    "luxury": 0,
                    "science": 60,
                },
            },
            "others_player": {
                2: {
                    "score": 95,
                    "is_alive": True,
                    "diplomatic_state": "peace",
                    "love": 20,
                },
            },
            "others_unit": {},
            "others_city": {},
            "unit": {
                100: {"owner": 0, "type_rule_name": "Settlers"},
                101: {"owner": 0, "type_rule_name": "Workers"},
                102: {"owner": 0, "type_rule_name": "Warriors"},
            },
            "city": {
                11: {"owner": 0, "size": 3},
            },
        }
        self.available_actions = {
            "dipl": {
                2: {
                    "add_clause_Peace_2_0_1": True,
                    "add_clause_ShareMap_2_0_1": True,
                },
            },
            "unit": {
                100: {"build city": True, "move North": True},
                101: {"build road": True, "mine": True},
                102: {"fortify": True, "move North": True},
            },
            "city": {
                11: {
                    "produce Settlers": True,
                    "produce Granary": True,
                    "produce Barracks": True,
                },
            },
            "tech": {
                "cur_player": {
                    "Pottery": True,
                    "Bronze Working": True,
                },
            },
            "gov": {
                0: {
                    "set sci lux tax 40 0 60": True,
                    "set sci lux tax 50 0 50": True,
                },
            },
        }
        return self.observation, self._info()

    def step(self, action):
        if action is not None:
            ctrl_type, actor_id, action_name = action
            legal = self.available_actions.get(ctrl_type, {}).get(actor_id, {})
            assert legal.get(action_name) is True, f"illegal mock action: {action!r}"
            self.actions_seen.append(action)
            del self.available_actions[ctrl_type][actor_id]
            if not self.available_actions[ctrl_type]:
                del self.available_actions[ctrl_type]
            if action == ("unit", 100, "build city"):
                self.observation["city"][12] = {"owner": 0, "size": 1}

        if not any(self.available_actions.values()):
            self._done = True
        return self.observation, 0.0, self._done, False, self._info()

    def _info(self):
        return {
            "turn": self.turn,
            "my_player_id": 0,
            "available_actions": self.available_actions,
        }


def _budget_config():
    return LLMBudgetConfig(
        max_calls_per_turn=10,
        max_calls_per_role_per_turn=10,
        min_turns_between_calls={
            "strategist": 0,
            "diplomat": 0,
            "science": 0,
            "critic": 0,
        },
    )


def test_mock_env_exercises_llm_subagents_tensor_bridge_and_arbiter():
    budget = _budget_config()
    strategist_client = StaticJSONClient({
        "expansion": 0.25,
        "military": 0.10,
        "tech": 0.25,
        "diplomacy": 0.40,
        "primary_rival": 2,
        "stance": {"2": "cooperative"},
        "tech_focus": ["Pottery"],
        "build_focus": ["Settlers", "Granary"],
        "notes": "mock integration: expand peacefully",
    })
    diplomat_client = StaticJSONClient({
        "action": "add_clause_Peace_2_0_1",
        "reason": "reciprocal peace is safe",
    })
    science_client = StaticJSONClient({
        "tech": "Pottery",
        "reason": "growth unlock",
    })
    governor_policy = InspectingGovernorPolicy()
    team = CivTeam(
        strategist_llm=OllamaStrategist(
            client=strategist_client,
            budget_config=budget,
        ),
        diplomat_llm=OllamaDiplomat(
            client=diplomat_client,
            budget_config=budget,
        ),
        science_llm=OllamaScienceAdvisor(
            client=science_client,
            budget_config=budget,
        ),
        governor_policy=governor_policy,
        strategist_replan_every=1,
        civ_id=0,
    )
    env = MockCivTeamEnv()
    obs, info = env.reset()

    for _ in range(12):
        action = team.act(obs, info)
        obs, _reward, terminated, _truncated, info = env.step(action)
        if terminated:
            break

    assert env._done is True
    assert env.actions_seen
    assert governor_policy.calls

    trace = team.blackboard.interaction_trace
    sources = Counter(record["source"] for record in trace)
    roles = Counter(record["role"] for record in trace)
    metrics = team.snapshot()["metrics"]
    report_names = set(team.snapshot()["subagent_reports"])

    assert sources["llm"] >= 1
    assert sources["tensor_policy"] >= 1
    assert roles["diplomat"] == 1
    assert roles["governor"] == 1
    assert metrics["goal_source.llm"] == 1.0
    assert metrics["swarm.agent.strategist"] == 1.0
    assert metrics["swarm.agent.diplomat"] == 1.0
    assert metrics["swarm.agent.science"] == 1.0
    assert metrics["bridge.tensor_context.governor"] >= 1.0
    assert "ownership.rejected" not in metrics
    assert {
        "settlement_planner",
        "cartographer_logistics",
        "territory_manager",
        "city_health_monitor",
        "city_plan",
        "interaction_budget",
        "threat_map",
    }.issubset(report_names)

    assert governor_policy.calls[-1]["city_plan"] is not None
    assert "settlement_planner" in governor_policy.calls[-1]["subagents"]
    assert "city_plan" in governor_policy.calls[-1]["subagents"]
    assert "Swarm agent: strategist" in strategist_client.messages[0][1]["content"]
    assert "subagent_reports" in diplomat_client.messages[0][1]["content"]
    assert "Called subagents" in science_client.messages[0][1]["content"]

    result = validate_trace_records(
        trace + [{
            "type": "summary",
            "snapshot": team.snapshot(),
            "game_results": {"mock": True},
        }],
        expect_sources=["llm", "tensor_policy"],
        expect_goal_sources=["llm"],
    )
    assert result["ok"] is True


def test_mock_env_trace_is_json_serializable_for_training_replay():
    team = CivTeam(governor_policy=InspectingGovernorPolicy(), civ_id=0)
    env = MockCivTeamEnv()
    obs, info = env.reset()

    for _ in range(8):
        action = team.act(obs, info)
        obs, _reward, terminated, _truncated, info = env.step(action)
        if terminated:
            break

    payload = "\n".join(
        json.dumps(record, default=str)
        for record in team.blackboard.interaction_trace
    )
    assert payload
    assert "action_tuple" in payload
    assert "subagent_reports" in payload
