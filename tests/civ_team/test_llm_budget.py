import pytest

from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.llm.budget import (
    LLMCallBudget,
    LLMBudgetConfig,
    LLMCallSkipped,
    select_model_for_task,
)
from civrealm.civ_team.llm.cache import LRUCache
from civrealm.civ_team.llm.diplomat_adapter import OllamaDiplomat
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.roles.science import ScienceRole


class FakeJSONClient:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def chat_json(self, messages):
        self.calls += 1
        return self.response


def _ctx(info=None, blackboard=None):
    return RoleContext(
        observation={},
        info=info or {},
        blackboard=blackboard or TeamBlackboard(),
        already_planned_actors=set(),
    )


def test_llm_budget_enforces_turn_and_role_cooldowns():
    cfg = LLMBudgetConfig(
        max_calls_per_turn=1,
        max_calls_per_role_per_turn=1,
        min_turns_between_calls={"diplomat": 2, "science": 0},
    )
    budget = LLMCallBudget(cfg)

    assert budget.try_acquire("diplomat", 10) == (True, "allowed")
    assert budget.try_acquire("science", 10) == (False, "turn_budget")
    assert budget.try_acquire("diplomat", 11) == (False, "role_cooldown")
    assert budget.try_acquire("diplomat", 12) == (True, "allowed")


def test_select_model_for_task_prefers_tiny_for_narrow_choices():
    cfg = LLMBudgetConfig(
        tiny_model="tiny",
        swarm_model="swarm-tiny",
        small_model="small",
        larger_model="large",
    )

    assert select_model_for_task(
        "diplomat", legal_count=3, config=cfg
    ) == "tiny"
    assert select_model_for_task(
        "science", legal_count=7, config=cfg
    ) == "tiny"
    assert select_model_for_task(
        "strategist", legal_count=0, config=cfg
    ) == "small"
    assert select_model_for_task(
        "strategist", swarm_agent=True, config=cfg
    ) == "swarm-tiny"
    assert select_model_for_task(
        "military", urgency=0.99, config=cfg
    ) == "large"


def test_lru_cache_accepts_tuple_keys_used_by_role_adapters():
    cache = LRUCache(capacity=2)
    cache.put(("dipl", 0.5, ("peace",)), "peace")

    assert cache.get(("dipl", 0.5, ("peace",))) == "peace"


def test_diplomat_skips_large_legal_set_without_client_call():
    bb = TeamBlackboard()
    ctx = _ctx({"turn": 3}, bb)
    client = FakeJSONClient({"action": "a"})
    diplomat = OllamaDiplomat(
        client=client,
        budget_config=LLMBudgetConfig(max_legal_actions_for_llm=2),
    )

    with pytest.raises(LLMCallSkipped, match="too_many_legal"):
        diplomat.choose_dipl(ctx, "dipl", 1, ["a", "b", "c"])

    assert client.calls == 0
    assert bb.metrics["llm.skipped.too_many_legal"] == 1.0
    assert bb.metrics["llm.skipped.diplomat.too_many_legal"] == 1.0


def test_diplomat_cache_hit_avoids_second_client_call_and_budget_spend():
    bb = TeamBlackboard()
    ctx = _ctx({"turn": 3}, bb)
    client = FakeJSONClient({"action": "peace"})
    diplomat = OllamaDiplomat(
        client=client,
        budget_config=LLMBudgetConfig(max_calls_per_turn=1),
    )

    legal = ["peace", "ceasefire"]

    assert diplomat.choose_dipl(ctx, "dipl", 1, legal) == "peace"
    assert diplomat.choose_dipl(ctx, "dipl", 1, legal) == "peace"
    assert client.calls == 1
    assert bb.metrics["llm.call.diplomat"] == 1.0
    assert bb.metrics["llm.cache_hit.diplomat"] == 1.0


def test_science_role_budget_skip_falls_back_without_invalid_metric():
    class SkippingScienceLLM:
        def choose_tech(self, ctx, legal):
            raise LLMCallSkipped("science", "too_many_legal")

    bb = TeamBlackboard()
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

    proposals = ScienceRole(llm=SkippingScienceLLM()).propose(_ctx(info, bb))

    assert len(proposals) == 1
    assert proposals[0].action_name == "Pottery"
    assert "fallback.invalid_llm" not in bb.metrics
    assert "science LLM skipped: too_many_legal" in bb.recent_events
