from civrealm.civ_team import CivTeam
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.foreign_relations import (
    diplomacy_grounding,
    relation_summary,
    update_foreign_relations,
)
from civrealm.civ_team.nn.set_transformer import gather_entities
from civrealm.civ_team.runtime.domain_model.state_summary import count_entities
from civrealm.civ_team.llm.strategist_adapter import OllamaStrategist
from civrealm.civ_team.llm.diplomat_adapter import OllamaDiplomat
from civrealm.civ_team.roles.base import RoleContext
from civrealm.civ_team.roles.diplomat import DiplomatRole


class CapturingJSONClient:
    def __init__(self, response):
        self.response = response
        self.messages = None

    def chat_json(self, messages):
        self.messages = messages
        return self.response


class CapturingDiplomatClient:
    def __init__(self, response):
        self.response = response
        self.messages = None
        self.calls = 0

    def chat_json(self, messages, temperature=None):
        self.messages = messages
        self.calls += 1
        return self.response


def _ctx(info, observation=None, blackboard=None):
    return RoleContext(
        observation=observation or {},
        info=info,
        blackboard=blackboard or TeamBlackboard(civ_id=0),
        already_planned_actors=set(),
    )


def _foreign_state():
    info = {"turn": 7, "my_player_id": 0}
    obs = {
        "others_player": {
            2: {
                "score": 140,
                "is_alive": True,
                "diplomatic_state": "war",
                "love": -80,
            }
        },
        "others_unit": {
            201: {"owner": 2},
            202: {"owner": 2},
            203: {"owner": 2},
        },
        "others_city": {
            301: {"owner": 2},
        },
    }
    return info, obs


def test_foreign_relations_update_from_game_state_and_sync_goal_stance():
    bb = TeamBlackboard(civ_id=0)
    info, obs = _foreign_state()

    relations = update_foreign_relations(bb, info, obs)

    relation = relations[2]
    assert relation.visible_units == 3
    assert relation.visible_cities == 1
    assert relation.stance == "hostile"
    assert relation.strategy == "deter_and_deescalate"
    assert bb.goals.stance[2] == "hostile"
    assert bb.goals.primary_rival_player_id == 2
    assert "P2: state=war" in relation_summary(relations)


def test_foreign_relations_update_from_raw_llmwrapper_observation_shape():
    bb = TeamBlackboard(civ_id=0)
    info = {"turn": 4, "my_player_id": 0}
    obs = {
        "player": {
            0: {"player_id": 0, "score": 80, "is_alive": True},
            2: {"player_id": 2, "score": 120, "is_alive": True, "love": "Hostile"},
        },
        "dipl": {
            2: {"diplomatic_state": 1},
        },
        "unit": {
            100: {"owner": 0, "x": 1, "y": 1},
            200: {"owner": 2, "x": 5, "y": 5},
            201: {"owner": 2, "x": 6, "y": 5},
        },
        "city": {
            10: {"owner": 0, "size": 2},
            20: {"owner": 2, "size": 3},
        },
    }

    relations = update_foreign_relations(bb, info, obs)

    relation = relations[2]
    assert relation.diplomatic_state == "War"
    assert relation.visible_units == 2
    assert relation.visible_cities == 1
    assert relation.stance == "hostile"


def test_count_and_tensor_gather_derive_others_from_raw_observation_shape():
    info = {"my_player_id": 0}
    obs = {
        "unit": {
            100: {"owner": 0, "x": 1},
            200: {"owner": 2, "x": 5},
        },
        "city": {
            10: {"owner": 0, "size": 2},
            20: {"owner": 2, "size": 3},
        },
        "player": {
            0: {"player_id": 0},
            2: {"player_id": 2},
        },
    }

    assert count_entities(info, obs, "others_unit") == 1
    assert count_entities(info, obs, "others_city") == 1
    assert count_entities(info, obs, "others_player") == 1
    assert len(gather_entities(info, obs, "others_unit")) == 1


def test_diplomacy_grounding_blocks_unilateral_concession_to_hostile_rival():
    bb = TeamBlackboard(civ_id=0)
    info, obs = _foreign_state()
    update_foreign_relations(bb, info, obs)

    grounded, kind, reason = diplomacy_grounding(
        "add_clause_ShareMap_2_0_1",
        bb.foreign_relations[2],
    )

    assert grounded is False
    assert kind == "concession"
    assert "hostile" in reason


def test_foreign_relations_preserve_last_known_state_under_partial_observation():
    bb = TeamBlackboard(civ_id=0)
    info, obs = _foreign_state()
    update_foreign_relations(bb, info, obs)

    update_foreign_relations(bb, {"turn": 8, "my_player_id": 0}, {})

    relation = bb.foreign_relations[2]
    assert relation.diplomatic_state == "war"
    assert relation.stance == "hostile"
    assert relation.last_seen_turn == 7


def test_diplomat_falls_back_when_llm_action_is_legal_but_ungrounded():
    class UngroundedDiplomatLLM:
        def choose_dipl(self, ctx, ctrl_type, actor_id, legal):
            return "add_clause_ShareMap_2_0_1"

    bb = TeamBlackboard(civ_id=0)
    info, obs = _foreign_state()
    info = {
        **info,
        "available_actions": {
            "dipl": {
                2: {
                    "add_clause_ShareMap_2_0_1": True,
                    "add_clause_Peace_2_0_1": True,
                }
            }
        },
    }
    update_foreign_relations(bb, info, obs)

    proposals = DiplomatRole(llm=UngroundedDiplomatLLM()).propose(
        _ctx(info, obs, bb)
    )

    assert len(proposals) == 1
    assert proposals[0].action_name == "add_clause_Peace_2_0_1"
    assert proposals[0].extra["source"] == "heuristic"
    assert proposals[0].extra["target_player"] == 2
    assert proposals[0].extra["target_stance"] == "hostile"
    assert bb.metrics["fallback.ungrounded_llm_diplomacy"] == 1.0
    assert bb.subagent_reports["diplomacy_review"]["report"]["decision"]["disposition"] == "veto"
    assert bb.latent_requests[-1]["request_type"] == "diplomacy_review"
    assert bb.review_decisions[-1]["authority_model"]


def test_diplomat_receives_primary_rival_dossier_and_repairs_action_locally():
    bb = TeamBlackboard(civ_id=0)
    info, obs = _foreign_state()
    update_foreign_relations(bb, info, obs)
    client = CapturingDiplomatClient({
        "choice": "add clause Peace 2 0 1",
        "reason": "hostility is high, de-escalate first",
    })
    advisor = OllamaDiplomat(client=client)

    pick = advisor.choose_dipl(
        _ctx(info, obs, bb),
        "dipl",
        2,
        ["add_clause_Peace_2_0_1"],
    )

    assert pick == "add_clause_Peace_2_0_1"
    assert client.calls == 1
    assert "Primary rival dossier P2" in client.messages[1]["content"]
    assert bb.metrics["llm.dossier.injected.diplomat"] == 1.0
    assert bb.metrics["llm.repair.local.diplomat"] == 1.0
    assert "llm.retry.diplomat" not in bb.metrics


def test_strategist_prompt_receives_foreign_relation_facts_and_parses_stance():
    bb = TeamBlackboard(civ_id=0)
    info, obs = _foreign_state()
    update_foreign_relations(bb, info, obs)
    client = CapturingJSONClient({
        "expansion": 0.1,
        "military": 0.6,
        "tech": 0.2,
        "diplomacy": 0.1,
        "primary_rival": 2,
        "stance": {"2": "hostile"},
        "tech_focus": ["Bronze Working"],
        "build_focus": ["Barracks"],
        "notes": "deter rival",
    })

    goal = OllamaStrategist(client=client).plan(_ctx(info, obs, bb))
    prompt = client.messages[1]["content"]

    assert "Foreign civilizations:" in prompt
    assert "P2: state=war" in prompt
    assert goal.primary_rival_player_id == 2
    assert goal.stance == {2: "hostile"}


def test_civteam_trace_includes_foreign_relations_for_selected_action():
    info, obs = _foreign_state()
    info = {
        **info,
        "available_actions": {
            "dipl": {
                2: {
                    "add_clause_Peace_2_0_1": True,
                    "add_clause_ShareMap_2_0_1": True,
                }
            }
        },
    }

    team = CivTeam(civ_id=0)
    action = team.act(obs, info)
    trace = team.snapshot()["trace"][-1]

    assert action == ("dipl", 2, "add_clause_Peace_2_0_1")
    assert trace["foreign_relations"][2]["stance"] == "hostile"
    assert team.snapshot()["foreign_relations"][2]["strategy"] == "deter_and_deescalate"
