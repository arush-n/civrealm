import json

import pytest

from civrealm.civ_team.llm.ollama_client import OllamaConfig
from civrealm.civ_team.llm.ollama_client import OllamaClient
from civrealm.civ_team.llm.resource_profile import (
    three_gb_quantized_test_profile,
)
from civrealm.civ_team.llm.budget import (
    LLMBudgetConfig,
    select_model_for_task,
    swarm_model_for_agent,
)
from civrealm.civ_team.llm.cache import state_signature
from civrealm.civ_team.llm.strategist_adapter import OllamaStrategist
from civrealm.civ_team.llm.async_strategist import AsyncStrategist
from civrealm.civ_team.llm.diplomat_adapter import OllamaDiplomat
from civrealm.civ_team.llm.science_adapter import OllamaScienceAdvisor
from civrealm.civ_team.llm.schemas import (
    GoalVectorResponse,
    LegalActionChoiceResponse,
    TechChoiceResponse,
    schema_text,
)
from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.roles.base import RoleContext


def test_ollama_config_defaults_to_local_qwen_2b(monkeypatch):
    monkeypatch.delenv("CIVTEAM_OLLAMA_MODEL", raising=False)

    assert OllamaConfig().model == "qwen3.5:2b"
    assert OllamaConfig().think is False


def test_ollama_config_model_env_override(monkeypatch):
    monkeypatch.setenv("CIVTEAM_OLLAMA_MODEL", "qwen3.5:4b")

    assert OllamaConfig().model == "qwen3.5:4b"


def test_swarm_agents_default_to_tiny_fast_model(monkeypatch):
    monkeypatch.delenv("CIVTEAM_OLLAMA_SWARM_MODEL", raising=False)
    monkeypatch.delenv("CIVTEAM_OLLAMA_TINY_MODEL", raising=False)

    cfg = LLMBudgetConfig()

    assert cfg.swarm_model == "qwen3.5:0.8b"
    assert swarm_model_for_agent("strategist", cfg) == "qwen3.5:0.8b"
    assert select_model_for_task("science", swarm_agent=True, config=cfg) == "qwen3.5:0.8b"


def test_swarm_model_env_override_reaches_default_adapter(monkeypatch):
    monkeypatch.setenv("CIVTEAM_OLLAMA_SWARM_MODEL", "qwen3.5:1.5b")

    strategist = OllamaStrategist()

    assert strategist.client.cfg.model == "qwen3.5:1.5b"
    assert strategist.client.cfg.timeout <= 30.0


def test_ollama_client_wraps_timeout_errors(monkeypatch):
    def fail_timeout(*args, **kwargs):
        raise TimeoutError("synthetic timeout")

    monkeypatch.setattr(
        "civrealm.civ_team.llm.ollama_client.urllib.request.urlopen",
        fail_timeout,
    )

    client = OllamaClient(OllamaConfig(model="qwen3.5:2b", timeout=0.01))
    with pytest.raises(RuntimeError, match="Ollama request failed"):
        client.chat([{"role": "user", "content": "hello"}])


def test_ollama_client_disables_thinking_by_default(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"message": {"content": "{\\"ok\\": true}"}}'

    def fake_urlopen(req, timeout):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(
        "civrealm.civ_team.llm.ollama_client.urllib.request.urlopen",
        fake_urlopen,
    )

    client = OllamaClient(OllamaConfig(model="qwen3.5:2b"))
    assert client.chat_json([{"role": "user", "content": "hello"}]) == {"ok": True}
    assert captured["payload"]["think"] is False


def test_ollama_client_can_omit_think_flag(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"message": {"content": "{\\"ok\\": true}"}}'

    def fake_urlopen(req, timeout):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr(
        "civrealm.civ_team.llm.ollama_client.urllib.request.urlopen",
        fake_urlopen,
    )

    client = OllamaClient(OllamaConfig(model="qwen3.5:2b", think=None))
    assert client.chat_json([{"role": "user", "content": "hello"}]) == {"ok": True}
    assert "think" not in captured["payload"]


def test_ollama_client_sends_keep_alive_when_configured(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"message": {"content": "{\\"ok\\": true}"}}'

    def fake_urlopen(req, timeout):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr(
        "civrealm.civ_team.llm.ollama_client.urllib.request.urlopen",
        fake_urlopen,
    )

    client = OllamaClient(OllamaConfig(model="qwen3.5:0.8b", keep_alive="0s"))
    assert client.chat_json([{"role": "user", "content": "hello"}]) == {"ok": True}
    assert captured["payload"]["keep_alive"] == "0s"


def test_ollama_client_reads_gpu_options_from_environment(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"message": {"content": "{\\"ok\\": true}"}}'

    def fake_urlopen(req, timeout):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setenv("CIVTEAM_OLLAMA_OPTIONS_JSON", '{"top_p": 0.9}')
    monkeypatch.setenv("CIVTEAM_OLLAMA_NUM_GPU", "999")
    monkeypatch.setenv("CIVTEAM_OLLAMA_MAIN_GPU", "0")
    monkeypatch.setenv("CIVTEAM_OLLAMA_LOW_VRAM", "false")
    monkeypatch.setattr(
        "civrealm.civ_team.llm.ollama_client.urllib.request.urlopen",
        fake_urlopen,
    )

    client = OllamaClient(OllamaConfig(model="qwen3.5:0.8b"))
    assert client.chat_json([{"role": "user", "content": "hello"}]) == {"ok": True}
    assert captured["payload"]["options"]["top_p"] == 0.9
    assert captured["payload"]["options"]["num_gpu"] == 999
    assert captured["payload"]["options"]["main_gpu"] == 0
    assert captured["payload"]["options"]["low_vram"] is False


def test_ollama_client_exposes_availability_probe(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"models": []}'

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(
        "civrealm.civ_team.llm.ollama_client.urllib.request.urlopen",
        fake_urlopen,
    )

    client = OllamaClient(OllamaConfig(host="http://ollama.test"))

    assert client.is_available() is True
    assert captured["url"] == "http://ollama.test/api/tags"
    assert captured["timeout"] == 2.0


def test_ollama_client_accepts_first_json_object_with_extra_text(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            content = '{"ok": true}\\n{"ignored": true}'
            return json.dumps({"message": {"content": content}}).encode("utf-8")

    monkeypatch.setattr(
        "civrealm.civ_team.llm.ollama_client.urllib.request.urlopen",
        lambda _req, timeout: FakeResponse(),
    )

    client = OllamaClient(OllamaConfig(model="qwen3.5:2b"))
    assert client.chat_json([{"role": "user", "content": "hello"}]) == {"ok": True}


def test_ollama_client_accepts_first_api_json_object(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            first = json.dumps({"message": {"content": "{\"ok\": true}"}})
            return f"{first}\n{json.dumps({'ignored': True})}".encode("utf-8")

    monkeypatch.setattr(
        "civrealm.civ_team.llm.ollama_client.urllib.request.urlopen",
        lambda _req, timeout: FakeResponse(),
    )

    client = OllamaClient(OllamaConfig(model="qwen3.5:2b"))
    assert client.chat_json([{"role": "user", "content": "hello"}]) == {"ok": True}


def test_three_gb_quantized_test_profile_defaults_to_tiny_model(monkeypatch):
    monkeypatch.delenv("CIVTEAM_OLLAMA_TEST_MODEL", raising=False)
    monkeypatch.delenv("CIVTEAM_OLLAMA_TEST_THINK", raising=False)

    profile = three_gb_quantized_test_profile()
    cfg = profile.ollama_config()

    assert profile.target_vram_gb <= 3.0
    assert cfg.model == "qwen3.5:0.8b"
    assert cfg.num_ctx <= 1024
    assert cfg.think is False
    assert cfg.keep_alive == "0s"


def test_three_gb_quantized_profile_can_enable_reasoning(monkeypatch):
    monkeypatch.setenv("CIVTEAM_OLLAMA_TEST_THINK", "true")

    cfg = three_gb_quantized_test_profile().ollama_config()

    assert cfg.think is True


def test_low_vram_env_switch_reaches_default_llm_adapters(monkeypatch):
    monkeypatch.setenv("CIVTEAM_LOW_VRAM_TEST", "1")
    monkeypatch.delenv("CIVTEAM_OLLAMA_TEST_MODEL", raising=False)

    strategist = OllamaStrategist()
    diplomat = OllamaDiplomat()
    science = OllamaScienceAdvisor()

    for adapter in (strategist, diplomat, science):
        assert adapter.client.cfg.model == "qwen3.5:0.8b"
        assert adapter.client.cfg.num_ctx <= 1024
        assert adapter.client.cfg.think is False
        assert adapter.client.cfg.keep_alive == "0s"


def test_goal_vector_zero_weights_normalize_to_balanced_goal():
    goal = GoalVector(
        expansion_weight=0.0,
        military_weight=0.0,
        tech_weight=0.0,
        diplomacy_weight=0.0,
    ).normalized()

    assert goal.expansion_weight == 0.25
    assert goal.military_weight == 0.25
    assert goal.tech_weight == 0.25
    assert goal.diplomacy_weight == 0.25


def test_pydantic_schemas_validate_llm_json_contracts():
    goal = GoalVectorResponse.model_validate({
        "expansion": 0.5,
        "military": 0.1,
        "tech": 0.3,
        "diplomacy": 0.1,
        "stance": {"2": "wary", "3": "unclear"},
        "tech_focus": "Pottery",
        "build_focus": ["Settlers"],
        "primary_rival": "null",
        "notes": "expand" * 80,
        "ignored": "field",
    }).to_goal_vector()
    action = LegalActionChoiceResponse.model_validate({
        "action": "accept treaty",
        "reason": "reciprocity",
    })
    tech = TechChoiceResponse.model_validate({
        "tech": "research tech Pottery 63",
        "reason": "growth",
    })

    assert goal.primary_rival_player_id is None
    assert goal.stance == {2: "wary", 3: "neutral"}
    assert goal.tech_focus == ["Pottery"]
    assert len(goal.notes) == 240
    assert action.action == "accept treaty"
    assert tech.tech == "research tech Pottery 63"
    assert "properties" in schema_text(GoalVectorResponse)


def test_strategist_retries_with_compact_schema_after_json_failure():
    class FlakyClient:
        def __init__(self):
            self.calls = []

        def chat_json(self, messages, temperature=None):
            self.calls.append({"messages": messages, "temperature": temperature})
            if len(self.calls) == 1:
                raise ValueError("malformed JSON")
            return {
                "expansion": 0.4,
                "military": 0.2,
                "tech": 0.3,
                "diplomacy": 0.1,
                "primary_rival": None,
                "stance": {},
                "tech_focus": ["Pottery"],
                "build_focus": ["Granary"],
                "notes": "retry succeeded",
            }

    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(1)
    ctx = RoleContext(
        observation={"city": {1: {"owner": 0}}, "unit": {}},
        info={"turn": 1, "my_player_id": 0},
        blackboard=bb,
        already_planned_actors=set(),
    )

    goal = OllamaStrategist(client=FlakyClient()).plan(ctx)

    assert goal.normalized().tech_weight > 0.0
    assert bb.metrics["llm.retry.strategist"] == 1.0


def test_strategist_retries_when_goal_json_violates_output_contract():
    class ContractClient:
        def __init__(self):
            self.calls = []

        def chat_json(self, messages, temperature=None):
            self.calls.append({"messages": messages, "temperature": temperature})
            if len(self.calls) == 1:
                return {
                    "expansion": 0,
                    "military": 0,
                    "tech": 0,
                    "diplomacy": 0,
                    "primary_rival": 9,
                    "stance": {"strategist": "cooperative"},
                    "tech_focus": ["settlement_planner"],
                    "build_focus": ["treasury"],
                    "notes": "invalid contract",
                }
            return {
                "expansion": 0.5,
                "military": 0.15,
                "tech": 0.25,
                "diplomacy": 0.10,
                "primary_rival": None,
                "stance": {},
                "tech_focus": ["Pottery"],
                "build_focus": ["Settlers"],
                "notes": "expand from one city",
            }

    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(1)
    ctx = RoleContext(
        observation={"city": {1: {"owner": 0}}, "unit": {}},
        info={"turn": 1, "my_player_id": 0},
        blackboard=bb,
        already_planned_actors=set(),
    )

    client = ContractClient()
    goal = OllamaStrategist(client=client).plan(ctx)

    assert goal.expansion_weight == 0.5
    assert goal.stance == {}
    assert goal.tech_focus == ["Pottery"]
    assert bb.metrics["llm.retry.strategist.contract"] == 1.0
    assert len(client.calls) == 2
    assert "Fix strategist JSON contract" in client.calls[1]["messages"][0]["content"]


def test_strategist_contract_repair_requires_threat_weighting():
    class ThreatClient:
        def __init__(self):
            self.calls = []

        def chat_json(self, messages, temperature=None):
            self.calls.append({"messages": messages, "temperature": temperature})
            if len(self.calls) == 1:
                return {
                    "expansion": 0.45,
                    "military": 0.15,
                    "tech": 0.25,
                    "diplomacy": 0.15,
                    "primary_rival": None,
                    "stance": {},
                    "tech_focus": ["Pottery"],
                    "build_focus": ["Settlers"],
                    "notes": "generic stability",
                }
            return {
                "expansion": 0.20,
                "military": 0.40,
                "tech": 0.20,
                "diplomacy": 0.20,
                "primary_rival": 2,
                "stance": {"2": "hostile"},
                "tech_focus": ["Bronze Working"],
                "build_focus": ["Warriors"],
                "notes": "visible enemy units force defensive priority",
            }

    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(6)
    ctx = RoleContext(
        observation={
            "city": {11: {"owner": 0}},
            "unit": {101: {"owner": 0}},
            "others_unit": {
                201: {"owner": 2},
                202: {"owner": 2},
            },
            "others_player": {2: {"player_id": 2, "diplomatic_state": "war"}},
        },
        info={"turn": 6, "my_player_id": 0},
        blackboard=bb,
        already_planned_actors=set(),
    )

    client = ThreatClient()
    goal = OllamaStrategist(client=client).plan(ctx)

    assert goal.military_weight == 0.35
    assert goal.primary_rival_player_id == 2
    assert goal.stance == {2: "hostile"}
    assert bb.metrics["llm.repair.local.strategist"] == 1.0
    assert len(client.calls) == 1


def test_science_repair_retry_records_llm_output():
    class FlakyScienceClient:
        def __init__(self):
            self.calls = 0

        def chat_json(self, _messages, temperature=None):
            self.calls += 1
            if self.calls == 1:
                return {"tech": "invented tech", "reason": "bad first pick"}
            return {
                "tech": "research tech Pottery 63",
                "reason": "repair uses exact legal action",
            }

    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(2)
    ctx = RoleContext(
        observation={},
        info={"turn": 2, "my_player_id": 0},
        blackboard=bb,
        already_planned_actors=set(),
    )

    action = OllamaScienceAdvisor(client=FlakyScienceClient()).choose_tech(
        ctx,
        ["research tech Pottery 63"],
    )

    assert action == "research tech Pottery 63"
    assert bb.metrics["llm.retry.science"] == 1.0
    assert bb.llm_outputs[-1]["agent"] == "science"


def test_diplomat_repair_retry_records_llm_output():
    class FlakyDiplomatClient:
        def __init__(self):
            self.calls = 0

        def chat_json(self, _messages, temperature=None):
            self.calls += 1
            if self.calls == 1:
                return {"action": "invented clause", "reason": "bad first pick"}
            return {
                "action": "meet Player 2",
                "reason": "repair uses exact legal action",
            }

    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(2)
    ctx = RoleContext(
        observation={},
        info={"turn": 2, "my_player_id": 0},
        blackboard=bb,
        already_planned_actors=set(),
    )

    action = OllamaDiplomat(client=FlakyDiplomatClient()).choose_dipl(
        ctx,
        "dipl",
        2,
        ["meet Player 2"],
    )

    assert action == "meet Player 2"
    assert bb.metrics["llm.retry.diplomat"] == 1.0
    assert bb.llm_outputs[-1]["agent"] == "diplomat"


def test_state_signature_includes_legal_actions_and_relation_pressure():
    base_info = {"turn": 4, "available_actions": {"unit": {10: {"move North": True}}}}
    changed_legal = {
        "turn": 4,
        "available_actions": {"unit": {10: {"build city": True}}},
    }
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(4)
    bb.foreign_relations = {
        2: {"diplomatic_state": "peace", "stance": "neutral", "threat": 0.1, "trust": 0.7}
    }
    tense_bb = TeamBlackboard(civ_id=0)
    tense_bb.begin_turn(4)
    tense_bb.foreign_relations = {
        2: {"diplomatic_state": "war", "stance": "hostile", "threat": 0.9, "trust": 0.1}
    }

    assert state_signature(base_info, blackboard=bb) != state_signature(
        changed_legal,
        blackboard=bb,
    )
    assert state_signature(base_info, blackboard=bb) != state_signature(
        base_info,
        blackboard=tense_bb,
    )


def test_state_signature_includes_grounded_advisor_reports():
    info = {"turn": 4, "available_actions": {"city": {10: {"produce Settlers": True}}}}
    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(4)
    changed = TeamBlackboard(civ_id=0)
    changed.begin_turn(4)
    changed.territory_plan = {
        "posture": "settle_frontier_now",
        "work_orders": [{"order": "found_city", "priority": 0.9}],
    }

    assert state_signature(info, blackboard=bb) != state_signature(
        info,
        blackboard=changed,
    )


def test_async_strategist_can_block_for_first_smoke_plan():
    class ImmediateStrategist:
        def plan(self, _ctx):
            return GoalVector(expansion_weight=0.7, tech_weight=0.3)

    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(1)
    ctx = RoleContext(
        observation={},
        info={"turn": 1},
        blackboard=bb,
        already_planned_actors=set(),
    )

    strategist = AsyncStrategist(
        inner=ImmediateStrategist(),
        first_plan_timeout=1.0,
    )

    goal = strategist.plan(ctx)

    assert goal is not None
    assert goal.expansion_weight == 0.7


def test_async_strategist_worker_uses_snapshot_not_live_context():
    class MutatingStrategist:
        def plan(self, ctx):
            ctx.info["turn"] = 99
            ctx.blackboard.fronts["max_threat"] = 0.99
            return GoalVector(expansion_weight=0.6, tech_weight=0.4)

    bb = TeamBlackboard(civ_id=0)
    bb.begin_turn(1)
    bb.fronts = {"max_threat": 0.1}
    info = {"turn": 1, "available_actions": {"unit": {1: {"move North": True}}}}
    ctx = RoleContext(
        observation={},
        info=info,
        blackboard=bb,
        already_planned_actors=set(),
    )

    strategist = AsyncStrategist(
        inner=MutatingStrategist(),
        first_plan_timeout=1.0,
    )

    goal = strategist.plan(ctx)

    assert goal is not None
    assert info["turn"] == 1
    assert bb.fronts["max_threat"] == 0.1
    assert bb.metrics["llm.async.ready.strategist"] == 1.0
