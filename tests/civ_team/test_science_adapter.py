from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.llm.science_adapter import (
    OllamaScienceAdvisor,
    _candidate_tech_actions,
    _match_legal_tech_action,
)
from civrealm.civ_team.roles.base import RoleContext


def test_science_llm_exact_tech_action_match():
    legal = [
        "set tech goal Advanced_Flight 1",
        "research tech Pottery 63",
    ]

    assert (
        _match_legal_tech_action("research tech Pottery 63", legal)
        == "research tech Pottery 63"
    )


def test_science_llm_maps_wrong_rule_suffix_to_exact_legal_action():
    legal = [
        "set tech goal Advanced_Flight 1",
        "research tech Pottery 63",
    ]

    assert (
        _match_legal_tech_action("set tech goal Advanced_Flight 30", legal)
        == "set tech goal Advanced_Flight 1"
    )


def test_science_llm_maps_bare_tech_name_when_unique():
    legal = [
        "set tech goal Advanced_Flight 1",
        "research tech Pottery 63",
    ]

    assert _match_legal_tech_action("Pottery", legal) == "research tech Pottery 63"


def test_science_llm_rejects_unknown_tech_intent():
    legal = [
        "set tech goal Advanced_Flight 1",
        "research tech Pottery 63",
    ]

    assert _match_legal_tech_action("Agriculture", legal) is None


def test_science_candidates_prefer_immediate_research_over_tech_goals():
    legal = [
        "set tech goal Advanced_Flight 1",
        "research tech Alphabet 2",
        "set tech goal Currency 20",
        "research tech Bronze_Working 9",
    ]

    candidates = _candidate_tech_actions(legal, ["Currency"], limit=10)

    assert candidates == [
        "research tech Alphabet 2",
        "research tech Bronze_Working 9",
    ]


def test_science_candidates_use_tech_goals_when_no_research_action_exists():
    legal = [
        "set tech goal Advanced_Flight 1",
        "set tech goal Currency 20",
    ]

    candidates = _candidate_tech_actions(legal, ["Currency"], limit=10)

    assert candidates == legal


def test_science_adapter_repairs_invalid_tiny_model_response():
    class FakeClient:
        def __init__(self):
            self.calls = 0

        def chat_json(self, messages, temperature=None):
            self.calls += 1
            if self.calls == 1:
                return {"tech": "Agriculture", "reason": "not legal"}
            return {"tech": "research tech Pottery 63", "reason": "early growth"}

    bb = TeamBlackboard()
    bb.begin_turn(1)
    ctx = RoleContext(
        observation={},
        info={"turn": 1, "available_actions": {}},
        blackboard=bb,
        already_planned_actors=set(),
    )
    advisor = OllamaScienceAdvisor(client=FakeClient())

    pick = advisor.choose_tech(ctx, [
        "set tech goal Advanced_Flight 1",
        "research tech Pottery 63",
    ])

    assert pick == "research tech Pottery 63"
    assert advisor.client.calls == 2
    assert bb.metrics["llm.retry.science"] == 1.0
    assert "fallback.invalid_llm" not in bb.metrics


def test_science_adapter_locally_repairs_wrong_rule_suffix_without_retry():
    class FakeClient:
        def __init__(self):
            self.calls = 0

        def chat_json(self, messages, temperature=None):
            self.calls += 1
            return {
                "tech": "set tech goal Advanced_Flight 30",
                "reason": "advanced flight remains the target",
            }

    bb = TeamBlackboard()
    bb.begin_turn(1)
    ctx = RoleContext(
        observation={},
        info={"turn": 1, "available_actions": {}},
        blackboard=bb,
        already_planned_actors=set(),
    )
    advisor = OllamaScienceAdvisor(client=FakeClient())

    pick = advisor.choose_tech(ctx, [
        "set tech goal Advanced_Flight 1",
        "research tech Pottery 63",
    ])

    assert pick == "set tech goal Advanced_Flight 1"
    assert advisor.client.calls == 1
    assert bb.metrics["llm.repair.local.science"] == 1.0
    assert "llm.retry.science" not in bb.metrics
