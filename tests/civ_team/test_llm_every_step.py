from civrealm.civ_team import CivTeam
from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.llm import (
    OllamaDiplomat,
    OllamaScienceAdvisor,
    OllamaStrategist,
    every_step_budget_config,
)
from civrealm.civ_team.llm.strategist_turn_cache import StrategistTurnCache
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.roles.strategist import StrategistRole


class StaticJSONClient:
    def __init__(self, response):
        self.response = response
        self.messages = []

    def chat_json(self, messages, **_kwargs):
        self.messages.append(messages)
        return self.response


class StepwiseLLMEnv:
    """Small Freeciv-shaped env that keeps the same turn across decisions."""

    def __init__(self):
        self.index = 0
        self.observation = {
            "player": {0: {"player_id": 0, "government_name": "Despotism"}},
            "others_player": {
                2: {
                    "score": 80,
                    "is_alive": True,
                    "diplomatic_state": "peace",
                    "love": 30,
                },
            },
            "city": {},
            "unit": {},
        }
        self.surfaces = [
            {"tech": {"cur_player": {"Pottery": True}}},
            {"tech": {"next_player": {"Pottery": True}}},
            {"dipl": {2: {"add_clause_Peace_2_0_1": True}}},
        ]

    def reset(self):
        self.index = 0
        return self.observation, self._info()

    def step(self, action):
        assert action is not None
        ctrl_type, actor_id, action_name = action
        legal = self.surfaces[self.index].get(ctrl_type, {}).get(actor_id, {})
        assert legal.get(action_name) is True
        self.index += 1
        return self.observation, 0.0, self.index >= len(self.surfaces), False, self._info()

    def _info(self):
        available = self.surfaces[self.index] if self.index < len(self.surfaces) else {}
        return {
            "turn": 1,
            "my_player_id": 0,
            "available_actions": available,
        }


def test_llm_every_step_forces_repeated_brain_calls_and_bypasses_action_cache():
    cfg = every_step_budget_config(max_calls_per_step=12)
    strategist_client = StaticJSONClient({
        "expansion": 0.25,
        "military": 0.10,
        "tech": 0.45,
        "diplomacy": 0.20,
        "primary_rival": 2,
        "stance": {"2": "cooperative"},
        "tech_focus": ["Pottery"],
        "build_focus": ["Granary"],
        "notes": "same-turn dense LLM interaction test",
    })
    science_client = StaticJSONClient({
        "tech": "Pottery",
        "reason": "repeat the grounded early tech choice",
    })
    diplomat_client = StaticJSONClient({
        "action": "add_clause_Peace_2_0_1",
        "reason": "reciprocal peace is safe",
    })
    team = CivTeam(
        strategist_llm=OllamaStrategist(
            client=strategist_client,
            budget_config=cfg,
        ),
        science_llm=OllamaScienceAdvisor(
            client=science_client,
            budget_config=cfg,
        ),
        diplomat_llm=OllamaDiplomat(
            client=diplomat_client,
            budget_config=cfg,
        ),
        strategist_replan_every=0,
        civ_id=0,
    )
    env = StepwiseLLMEnv()
    obs, info = env.reset()

    actions = []
    terminated = False
    while not terminated:
        action = team.act(obs, info)
        actions.append(action)
        obs, _reward, terminated, _truncated, info = env.step(action)

    metrics = team.snapshot()["metrics"]
    sources = [record["source"] for record in team.blackboard.interaction_trace]

    assert len(actions) == 3
    assert len(strategist_client.messages) == 3
    assert len(science_client.messages) == 2
    assert len(diplomat_client.messages) == 1
    assert metrics["llm.call.strategist"] == 3.0
    assert metrics["llm.call.science"] == 2.0
    assert metrics["llm.call.diplomat"] == 1.0
    assert metrics["goal_source.llm"] == 3.0
    assert "llm.cache_hit.science" not in metrics
    assert sources == ["llm", "llm", "llm"]
    outputs = team.snapshot()["llm_outputs"]
    assert {row["agent"] for row in outputs} >= {"strategist", "science", "diplomat"}
    assert all(row["text"] for row in outputs)


def test_llm_turn_cache_reuses_same_turn_outputs_without_blocking_actions(monkeypatch):
    monkeypatch.setenv("CIVTEAM_STRATEGIST_TURN_CACHE", "1")
    monkeypatch.setenv("CIVTEAM_SCIENCE_TURN_CACHE", "1")
    cfg = every_step_budget_config(max_calls_per_step=12)
    strategist_client = StaticJSONClient({
        "expansion": 0.25,
        "military": 0.10,
        "tech": 0.45,
        "diplomacy": 0.20,
        "primary_rival": 2,
        "stance": {"2": "cooperative"},
        "tech_focus": ["Pottery"],
        "build_focus": ["Granary"],
        "notes": "cache this same-turn strategic intent",
    })
    science_client = StaticJSONClient({
        "tech": "Pottery",
        "reason": "repeat the grounded early tech choice",
    })
    diplomat_client = StaticJSONClient({
        "action": "add_clause_Peace_2_0_1",
        "reason": "reciprocal peace is safe",
    })
    team = CivTeam(
        strategist_llm=OllamaStrategist(
            client=strategist_client,
            budget_config=cfg,
        ),
        science_llm=OllamaScienceAdvisor(
            client=science_client,
            budget_config=cfg,
        ),
        diplomat_llm=OllamaDiplomat(
            client=diplomat_client,
            budget_config=cfg,
        ),
        strategist_replan_every=0,
        civ_id=0,
    )
    env = StepwiseLLMEnv()
    obs, info = env.reset()

    actions = []
    terminated = False
    while not terminated:
        action = team.act(obs, info)
        actions.append(action)
        obs, _reward, terminated, _truncated, info = env.step(action)

    metrics = team.snapshot()["metrics"]

    assert len(actions) == 3
    assert len(strategist_client.messages) == 1
    assert metrics["llm.call.strategist"] == 1.0
    assert metrics["llm.cache_hit.strategist"] == 2.0
    assert metrics["goal_source.llm"] == 1.0
    assert len(science_client.messages) == 1
    assert metrics["llm.call.science"] == 1.0
    assert metrics["llm.cache_hit.science"] == 1.0
    assert len(diplomat_client.messages) == 1
    assert [record["source"] for record in team.blackboard.interaction_trace] == [
        "llm",
        "llm",
        "llm",
    ]


def test_strategist_turn_cache_survives_same_turn_city_count_changes():
    cache = StrategistTurnCache(enabled=True)
    bb = TeamBlackboard(civ_id=0)
    info = {"turn": 1, "my_player_id": 0, "available_actions": {}}
    first = RoleContext(
        observation={"city": {}, "unit": {100: {}, 101: {}}},
        info=info,
        blackboard=bb,
        already_planned_actors=set(),
    )
    second = RoleContext(
        observation={"city": {121: {}}, "unit": {101: {}}},
        info=info,
        blackboard=bb,
        already_planned_actors=set(),
    )
    goal = GoalVector(expansion_weight=0.6, military_weight=0.1)

    cache.put(first, goal)
    cached = cache.get(second)

    assert cached is not None
    assert cached.expansion_weight == goal.normalized().expansion_weight
    assert bb.metrics["llm.cache_hit.strategist"] == 1.0
    assert bb.metrics["llm.cache.hit.strategist"] == 1.0
    assert "llm.cache.miss.strategist" not in bb.metrics


def test_strategist_turn_cache_caches_same_turn_llm_failure_fallback(monkeypatch):
    class FailingLLM:
        def __init__(self):
            self.calls = 0

        def plan(self, _ctx):
            self.calls += 1
            raise RuntimeError("local model timed out")

    monkeypatch.setenv("CIVTEAM_STRATEGIST_TURN_CACHE", "1")
    llm = FailingLLM()
    role = StrategistRole(llm=llm, replan_every=0)
    bb = TeamBlackboard(civ_id=0)
    info = {"turn": 1, "my_player_id": 0, "available_actions": {}}
    first = RoleContext(
        observation={"city": {}, "unit": {100: {}, 101: {}}},
        info=info,
        blackboard=bb,
        already_planned_actors=set(),
    )
    second = RoleContext(
        observation={"city": {121: {}}, "unit": {101: {}}},
        info=info,
        blackboard=bb,
        already_planned_actors=set(),
    )

    role.propose(first)
    role.propose(second)

    assert llm.calls == 1
    assert bb.metrics["fallback.invalid_llm"] == 1.0
    assert bb.metrics["llm.cache_store.strategist_fallback"] == 1.0
    assert bb.metrics["llm.cache_hit.strategist"] == 1.0


def test_strategist_reuses_last_valid_llm_goal_after_later_model_failure():
    class FlakyLLM:
        def __init__(self):
            self.calls = 0

        def plan(self, _ctx):
            self.calls += 1
            if self.calls == 1:
                return GoalVector(
                    expansion_weight=0.55,
                    military_weight=0.15,
                    tech_weight=0.20,
                    diplomacy_weight=0.10,
                    tech_focus=["Pottery"],
                    build_focus=["Settlers"],
                    notes="valid model-owned expansion plan",
                )
            raise RuntimeError("local model timed out")

    llm = FlakyLLM()
    role = StrategistRole(llm=llm, replan_every=0)
    bb = TeamBlackboard(civ_id=0)
    first = RoleContext(
        observation={"city": {}, "unit": {100: {}, 101: {}}},
        info={"turn": 1, "my_player_id": 0, "available_actions": {}},
        blackboard=bb,
        already_planned_actors=set(),
    )
    second = RoleContext(
        observation={"city": {121: {}}, "unit": {101: {}}},
        info={"turn": 2, "my_player_id": 0, "available_actions": {}},
        blackboard=bb,
        already_planned_actors=set(),
    )

    role.propose(first)
    role.propose(second)

    assert llm.calls == 2
    assert bb.metrics["goal_source.llm"] == 1.0
    assert bb.metrics["goal_source.llm_stale_reuse"] == 1.0
    assert bb.metrics["llm.reuse_last_valid.strategist"] == 1.0
    assert "fallback.invalid_llm" not in bb.metrics
    assert "goal_source.heuristic" not in bb.metrics
    assert any("reused last valid LLM goal" in event for event in bb.recent_events)


def test_tiny_strategist_prompt_uses_compact_gameplay_context(monkeypatch):
    monkeypatch.setenv("CIVTEAM_TINY_STRATEGIST_PROMPT", "1")
    client = StaticJSONClient({
        "expansion": 0.55,
        "military": 0.15,
        "tech": 0.20,
        "diplomacy": 0.10,
        "primary_rival": None,
        "stance": {},
        "tech_focus": ["Pottery"],
        "build_focus": ["Settlers", "Workers", "Granary"],
        "notes": "compact tiny-model prompt",
    })
    bb = TeamBlackboard(civ_id=0)
    ctx = RoleContext(
        observation={"city": {}, "unit": {100: {}, 101: {}}},
        info={"turn": 1, "my_player_id": 0, "available_actions": {}},
        blackboard=bb,
        already_planned_actors=set(),
    )

    goal = OllamaStrategist(client=client).plan(ctx)
    messages = client.messages[0]

    assert goal.expansion_weight > goal.military_weight
    assert "Pydantic JSON schema" not in messages[0]["content"]
    assert len(messages[0]["content"]) < 600
    assert len(messages[1]["content"]) < 1400
    assert "below 3 cities" in messages[1]["content"]
