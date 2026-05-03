from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.government.orchestrator import build_government_plan
from civrealm.civ_team.knowledge.freeciv_manual import (
    compact_manual_card,
    manual_card_for_agent,
    parent_manual_context,
)
from civrealm.civ_team.llm.swarm_runtime import (
    build_swarm_context,
    render_swarm_context,
)
from civrealm.civ_team.roles.base import RoleContext


def _ctx(info=None, observation=None, blackboard=None):
    return RoleContext(
        observation=observation or {
            "city": {11: {"owner": 0, "size": 3}},
            "unit": {7: {"owner": 0, "type_name": "Settlers"}},
            "player": {0: {"gold": 50}},
        },
        info=info or {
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


def test_freeciv_manual_cards_are_role_scoped_and_cited():
    governor = manual_card_for_agent("governor")
    diplomat = manual_card_for_agent("diplomat")

    assert governor.ctrl_types == ["city"]
    assert any("Economy" in ref.title for ref in governor.references)
    assert any("Diplomacy" in ref.title for ref in diplomat.references)
    assert all(ref.url.startswith("https://freeciv.fandom.com/wiki/") for ref in diplomat.references)
    assert "legal diplomacy affordances" in " ".join(diplomat.operating_rules)


def test_parent_manual_context_describes_one_layer_subagents():
    context = parent_manual_context(
        "strategist",
        ["settlement_planner", "defense_planner"],
    )

    assert "settlement_planner" in context["parent"]["one_layer_subagents"]
    assert context["subagents"]["settlement_planner"]["specialty"].startswith("where expansion")
    assert any(
        "Settlers create cities" in ref["mechanic"]
        for ref in context["subagents"]["settlement_planner"]["references"]
    )


def test_government_context_slices_include_recipient_manual_briefing():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(expansion_weight=0.8, tech_weight=0.1)

    build_government_plan(_ctx(blackboard=bb))
    briefing = bb.government_contexts["settlement_planner"]["manual_briefing"]

    assert briefing["agent"] == "settlement_planner"
    assert briefing["specialty"] == "where expansion pressure should go next"
    assert any(ref["url"].endswith("/Cities") for ref in briefing["references"])
    assert "raw_observation" in bb.government_contexts["settlement_planner"]["excluded_state"]


def test_swarm_context_and_prompt_receive_manual_and_subagent_briefings():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(expansion_weight=0.8, military_weight=0.05)
    context = build_swarm_context(
        _ctx(blackboard=bb),
        "strategist",
        requested_tools=["freeciv_manual", "government_context"],
    )
    text = render_swarm_context(context, max_chars=3000)

    assert "freeciv_manual" in context["tools"]
    assert context["tools"]["freeciv_manual"]["agent"] == "strategist"
    assert "settlement_planner" in context["manual_context"]["subagents"]
    assert "Freeciv manual grounding:" in text
    assert any(
        "balanced victory" in ref["title"]
        for ref in context["manual_context"]["parent"]["references"]
    )
    assert "manual_briefing" in str(context["tools"]["government_context"])


def test_compact_manual_card_falls_back_for_department_aliases():
    card = compact_manual_card("interior_department")

    assert card["agent"] == "interior_department"
    assert card["specialty"] == "cabinet routing and one-layer delegation"
    assert card["references"]
