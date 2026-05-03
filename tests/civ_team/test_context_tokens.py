from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.government.orchestrator import build_government_plan
from civrealm.civ_team.llm.context_payload import (
    llm_agent_payload,
    render_llm_agent_payload,
)
from civrealm.civ_team.llm.context_tokens import (
    render_topic_tokens,
    topics_from_agent_payload,
)
from civrealm.civ_team.llm.swarm_runtime import (
    build_swarm_context,
    render_swarm_context,
)
from civrealm.civ_team.roles.base import RoleContext


def _ctx(blackboard=None):
    return RoleContext(
        observation={
            "city": {11: {"owner": 0, "size": 3}},
            "unit": {7: {"owner": 0, "type_name": "Settlers"}},
            "player": {0: {"gold": 50}},
        },
        info={
            "turn": 1,
            "my_player_id": 0,
            "available_actions": {
                "city": {11: {"produce Settlers": True}},
                "unit": {7: {"build city": True}},
                "tech": {0: {"research Pottery": True}},
            },
        },
        blackboard=blackboard or TeamBlackboard(civ_id=0),
        already_planned_actors=set(),
    )


def test_agent_payload_renders_semantic_topic_tokens_before_legacy_dicts():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(expansion_weight=0.8, tech_weight=0.1)
    ctx = _ctx(bb)
    build_government_plan(ctx)

    payload = llm_agent_payload(ctx, "strategist")
    topics = topics_from_agent_payload("strategist", payload)
    text = render_llm_agent_payload(payload, max_chars=1100)

    assert {topic.topic_id for topic in topics}.issuperset({
        "decision_brief",
        "role_identity",
        "government_scope",
        "legal_affordances",
        "manual_grounding",
        "political_structure",
    })
    assert "<civ_context version=\"topic_tokens.v1\">" in text
    assert "<topic id=\"decision_brief\"" in text
    assert "<topic id=\"legal_affordances\"" in text
    assert "frontier_cabinet" in text
    assert "must not emit env actions" in text
    assert "Agent-local state:" in text


def test_swarm_context_renders_parent_child_topic_tokens():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(expansion_weight=0.8, military_weight=0.05)
    context = build_swarm_context(_ctx(bb), "strategist")
    text = render_swarm_context(context, max_chars=3200)

    assert "Semantic topic tokens:" in text
    assert "<topic id=\"decision_brief\"" in text
    assert "<topic id=\"political_structure\"" in text
    assert "<topic id=\"subagent_map\"" in text
    assert "settlement_planner" in text
    assert "Tool context:" in text


def test_topic_token_renderer_respects_budget_and_keeps_topic_headers():
    topics = topics_from_agent_payload("strategist", {
        "agent_name": "strategist",
        "government_context": {
            "recipient": "strategist",
            "departments": ["interior"],
            "manual_briefing": {
                "specialty": "long-horizon doctrine",
                "operating_rules": ["x" * 1000],
            },
        },
    })

    text = render_topic_tokens(topics, max_chars=420)

    assert text.startswith("<civ_context")
    assert "<topic id=" in text
    assert len(text) <= 460
