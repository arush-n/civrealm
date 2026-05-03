from civrealm.civ_team import CivTeam
from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.foreign_relations import ForeignRelation
from civrealm.civ_team.llm.budget import LLMBudgetConfig
from civrealm.civ_team.llm.science_adapter import OllamaScienceAdvisor
from civrealm.civ_team.llm.swarm_runtime import build_swarm_context
from civrealm.civ_team.roles.base import RoleContext


class CapturingClient:
    def __init__(self, response):
        self.response = response
        self.messages = None

    def chat_json(self, messages):
        self.messages = messages
        return self.response


def _ctx(info=None, observation=None, blackboard=None):
    return RoleContext(
        observation=observation or {},
        info=info or {"turn": 1},
        blackboard=blackboard or TeamBlackboard(civ_id=0),
        already_planned_actors=set(),
    )


def test_shared_state_owner_guard_prevents_agent_overwrite():
    bb = TeamBlackboard()

    assert bb.set_shared_state("fronts", {"max_threat": 0.2}, "threat_map")
    assert not bb.set_shared_state("fronts", {"max_threat": 0.9}, "city_plan")

    assert bb.fronts == {"max_threat": 0.2}
    assert bb.metrics["state_write.rejected"] == 1.0


def test_memory_store_rejects_cross_writer_overwrite_by_default():
    bb = TeamBlackboard()

    first = bb.write_memory("agent", "fact", {"x": 1}, "strategist")
    second = bb.write_memory("agent", "fact", {"x": 2}, "diplomat")

    assert first.ok is True
    assert second.ok is False
    assert bb.memory.get("agent", "fact") == {"x": 1}
    assert bb.metrics["memory.write.rejected"] == 1.0


def test_abstract_agents_read_relevant_memory_without_full_context():
    bb = TeamBlackboard(civ_id=0)
    bb.write_memory(
        "policy.frontier",
        "settler_rule",
        {"memory_text": "When expansion pressure is high, settlement planning should prioritize legal city founding."},
        "strategy_tutor",
        tags=["shared", "strategy", "settlement", "interior"],
    )
    bb.write_memory(
        "policy.science",
        "pottery_rule",
        {"memory_text": "Science should prefer Pottery when granaries are planned."},
        "research_planner",
        tags=["shared", "science", "research"],
    )

    cues = bb.query_memory_for_agent(
        "settlement_planner",
        departments=["interior"],
        subdepartments=["settlement_planner"],
        purpose="choose policy for early city founding",
        limit=1,
    )

    assert len(cues) == 1
    assert cues[0]["namespace"] == "policy.frontier"
    assert "settlement" in cues[0]["matched_terms"]
    assert "memory.query.settlement_planner" in bb.metrics


def test_swarm_context_uses_allowed_tools_and_records_memory():
    bb = TeamBlackboard(civ_id=0)
    bb.foreign_relations = {
        2: ForeignRelation(player_id=2, threat=0.7, trust=0.2, stance="hostile")
    }
    bb.fronts = {"max_threat": 0.7}
    context = build_swarm_context(
        _ctx(blackboard=bb),
        "diplomat",
        requested_tools=["foreign_relations", "fronts", "city_plans"],
    )

    assert "foreign_relations" in context["tools"]
    assert "fronts" in context["tools"]
    assert "city_plans" not in context["tools"]
    assert context["denied_tools"] == ["city_plans"]
    assert bb.metrics["swarm.agent.diplomat"] == 1.0
    assert "swarm.diplomat" in bb.memory.namespace_owners


def test_swarm_agent_memory_tool_returns_scoped_retrieval():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(expansion_weight=0.8)
    bb.write_memory(
        "policy.frontier",
        "settler_rule",
        {"memory_text": "The president should send settlement_planner context before asking tensors to found cities."},
        "strategy_tutor",
        tags=["shared", "strategy", "settlement", "interior", "strategist"],
    )

    context = build_swarm_context(
        _ctx(blackboard=bb),
        "strategist",
        requested_tools=["agent_memory"],
    )
    memory_tool = context["tools"]["agent_memory"]

    assert memory_tool["mode"] == "scoped_relevance"
    assert memory_tool["agent"] == "strategist"
    assert memory_tool["cue_count"] >= 1
    assert memory_tool["excluded"]["full_memory_snapshot"] is True


def test_llm_adapter_prompt_includes_swarm_tool_context():
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(tech_weight=0.8)
    bb.fronts = {"max_threat": 0.1}
    client = CapturingClient({"tech": "Pottery", "reason": "growth"})

    pick = OllamaScienceAdvisor(client=client).choose_tech(
        _ctx(
            info={
                "turn": 4,
                "available_actions": {"tech": {0: {"Pottery": True}}},
            },
            blackboard=bb,
        ),
        ["Pottery"],
    )
    prompt = client.messages[1]["content"]

    assert pick == "Pottery"
    assert "Swarm agent: science" in prompt
    assert "Tool context:" in prompt
    assert "Agent-local state:" in prompt
    assert "Office/persona:" in prompt
    assert "office': 'science_minister'" in prompt or '"office": "science_minister"' in prompt
    assert bb.metrics["swarm.tool.goal_vector"] == 1.0


def test_science_adapter_subsets_large_legal_set_instead_of_skipping_llm():
    legal = [
        "set tech goal Advanced Flight 1",
        "research tech Alphabet 2",
        "set tech goal Amphibious Warfare 3",
        "set tech goal Astronomy 4",
        "set tech goal Atomic Theory 5",
        "set tech goal Bronze Working 6",
        "research tech Pottery 63",
        "set tech goal Currency 64",
        "set tech goal The Wheel 65",
    ]
    bb = TeamBlackboard(civ_id=0)
    bb.goals = GoalVector(tech_weight=0.7, tech_focus=["Pottery"])
    client = CapturingClient({"tech": "Pottery", "reason": "growth"})

    pick = OllamaScienceAdvisor(
        client=client,
        budget_config=LLMBudgetConfig(
            max_legal_actions_for_llm=4,
            min_turns_between_calls={},
        ),
    ).choose_tech(_ctx(info={"turn": 3}, blackboard=bb), legal)

    prompt = client.messages[1]["content"]
    assert pick == "research tech Pottery 63"
    assert "Legal candidates:" in prompt
    assert "research tech Pottery 63" in prompt
    assert "set tech goal Astronomy 4" not in prompt
    assert bb.metrics["llm.call.science"] == 1.0
    assert bb.metrics["llm.legal_subset.science"] == 1.0
    assert "llm.skipped.too_many_legal" not in bb.metrics


def test_tensor_policy_receives_llm_and_advisor_state_through_role_context():
    class InspectingPolicy:
        def __init__(self):
            self.saw_goal = False
            self.saw_city_plan = False

        def act_city(self, ctx, city_id, legal):
            self.saw_goal = ctx.blackboard.goals.expansion_weight > 0
            self.saw_city_plan = city_id in ctx.blackboard.city_plans
            return legal[0], 0.9

    policy = InspectingPolicy()
    info = {
        "turn": 1,
        "my_player_id": 0,
        "available_actions": {
            "city": {
                11: {
                    "produce Granary": True,
                    "produce Settlers": True,
                }
            }
        },
    }
    obs = {"city": {11: {"owner": 0, "size": 3}}}

    team = CivTeam(civ_id=0, governor_policy=policy)
    action = team.act(obs, info)
    snap = team.snapshot()

    assert action == ("city", 11, "produce Settlers")
    assert policy.saw_goal is True
    assert policy.saw_city_plan is True
    assert snap["metrics"]["bridge.tensor_context.governor"] == 1.0
    assert "tensor_bridge" in snap["memory"]["namespace_owners"]


def test_focused_tensor_agent_metadata_tracks_settlement_executor():
    class SettlerPolicy:
        def act_unit(self, ctx, actor_id, legal):
            assert ctx.blackboard.government_contexts
            return "build city", 0.91

    team = CivTeam(
        civ_id=0,
        engineer_policy=SettlerPolicy(),
        source_policy="prefer_model",
    )
    info = {
        "turn": 1,
        "my_player_id": 0,
        "available_actions": {
            "unit": {
                7: {
                    "build city": True,
                    "move North": True,
                }
            }
        },
    }
    obs = {"unit": {7: {"owner": 0, "type_name": "Settlers"}}}

    action = team.act(obs, info)
    snap = team.snapshot()
    trace = snap["trace"][-1]

    assert action == ("unit", 7, "build city")
    assert trace["source"] == "tensor_policy"
    assert trace["tensor_agent"] == "settlement_executor"
    assert trace["actor_context"]["tensor_agent"] == "settlement_executor"
    assert trace["actor_context"]["tensor_tasks"][0]["tensor_agent"] == "settlement_executor"
    assert snap["metrics"]["tensor_agent_action.settlement_executor"] == 1.0
    assert "settlement_executor" in snap["agent_states"]["agents"]
