from civrealm.civ_team.llm.memory_reflector import (
    DeterministicEpisodeMemoryProcessor,
    LLMEpisodeMemoryProcessor,
)


class FakeClient:
    class Cfg:
        model = "fake-qwen"

    cfg = Cfg()

    def __init__(self):
        self.messages = []

    def chat_json(self, messages, temperature=None):
        self.messages.append(messages)
        assert "Council memory state" in messages[-1]["content"]
        assert "Episode facts" in messages[-1]["content"]
        return {
            "memory_kind": "directive",
            "memory_text": "The council keeps the frontier wide but watched.",
            "lesson": "Settlement worked when pressure stayed low.",
            "emotional_tone": "watchful",
            "style_bias": {"expansion": 0.2, "military": -0.4},
            "tags": ["frontier", "settlement"],
            "next_question": "Can settlers move without escort?",
            "salience": 0.9,
            "facets": {"focus": "escort settlers"},
        }


class RepeatingClient(FakeClient):
    def chat_json(self, messages, temperature=None):
        self.messages.append(messages)
        return {
            "memory_kind": "opportunity",
            "memory_text": "Ada repeats settlement growth while staying peaceful.",
            "lesson": "Ada repeats settlement growth while staying peaceful.",
            "emotional_tone": "steady",
            "style_bias": {"expansion": 0.12},
            "tags": ["settlement"],
            "next_question": "What bottleneck appears next?",
            "salience": 0.8,
            "facets": {"focus": "repeat"},
        }


class LongMemoryClient(FakeClient):
    def chat_json(self, messages, temperature=None):
        self.messages.append(messages)
        return {
            "memory_kind": "chronicle",
            "memory_text": (
                "Ada writes an excessively long procedural account of the episode "
                "that keeps adding explanatory clauses about settlers, city growth, "
                "peaceful expansion, rival behavior, future bottlenecks, and council "
                "temperament until the memory becomes too verbose for retrieval, "
                "ranking, prompt reuse, compact council reflection, and later doctrine "
                "comparison across many future episodes."
            ),
            "lesson": "Expansion worked.",
            "emotional_tone": "focused",
            "style_bias": {"expansion": 0.1},
            "tags": ["long"],
            "next_question": "What was concise?",
            "salience": 0.7,
            "facets": {},
        }


class BrokenJsonTextClient:
    class Cfg:
        model = "fake-qwen"

    cfg = Cfg()

    def chat_json(self, messages, temperature=None):
        raise ValueError("malformed json")

    def chat(self, messages, json_format=None, temperature=None):
        return "Ada remembers that settlement momentum held while conflict stayed low."


class UngroundedTextClient(BrokenJsonTextClient):
    def chat(self, messages, json_format=None, temperature=None):
        return "Ada seized the frontier through conquest."


class FractionalCityClient(FakeClient):
    def chat_json(self, messages, temperature=None):
        self.messages.append(messages)
        return {
            "memory_kind": "opportunity",
            "memory_text": "Ada grew to 4.5 cities while staying peaceful.",
            "lesson": "Expansion worked.",
            "emotional_tone": "focused",
            "style_bias": {"expansion": 0.1},
            "tags": ["city"],
            "next_question": "Where next?",
            "salience": 0.8,
            "facets": {},
        }


class LabelMemoryClient(FakeClient):
    def chat_json(self, messages, temperature=None):
        self.messages.append(messages)
        return {
            "memory_kind": "chronicle",
            "memory_text": "Ada Frontier Council: expansion worked from the frontier ledger.",
            "lesson": "Expansion worked.",
            "emotional_tone": "focused",
            "style_bias": {"expansion": 0.1},
            "tags": ["label"],
            "next_question": "What changed?",
            "salience": 0.7,
            "facets": {},
        }


def test_llm_episode_memory_processor_normalizes_persona_memory():
    processor = LLMEpisodeMemoryProcessor(
        client=FakeClient(),
        persona="frontier_scribe",
    )

    memory = processor.process_episode({
        "scenario_id": "settler_race",
        "chosen_style": "expansion",
        "score_delta": 3.0,
        "objective_id": "peaceful_expansion",
    })

    assert memory["source"] == "ollama"
    assert memory["persona"]["persona_id"] == "frontier_scribe"
    assert memory["identity"]["identity_id"] == "ada_compact"
    assert memory["divergence_axis"] == "frontier expansion and settlement compounding"
    assert memory["memory_style"] == "natural_language"
    assert "frontier" in memory["memory_text"].lower()
    assert memory["memory_kind"] == "directive"
    assert memory["salience"] == 0.9
    assert memory["facets"]["focus"] == "escort settlers"
    assert memory["style_bias"]["expansion"] == 0.2
    assert memory["style_bias"]["military"] == -0.35
    assert memory["lineage_before"]["episodes"] == 0
    assert memory["lineage_after"]["episodes"] == 1


def test_personas_share_identity_but_diverge_on_declared_axis():
    frontier = LLMEpisodeMemoryProcessor(client=FakeClient(), persona="frontier_scribe")
    merchant = LLMEpisodeMemoryProcessor(client=FakeClient(), persona="merchant_senate")

    frontier_memory = frontier.process_episode({
        "scenario_id": "balanced_duel",
        "chosen_style": "expansion",
        "score_delta": 1.0,
    })
    merchant_memory = merchant.process_episode({
        "scenario_id": "balanced_duel",
        "chosen_style": "diplomacy",
        "score_delta": 1.0,
    })

    assert frontier_memory["identity"]["identity_id"] == merchant_memory["identity"]["identity_id"]
    assert frontier_memory["divergence_axis"] != merchant_memory["divergence_axis"]


def test_llm_memory_processor_rewrites_label_formatted_memory_text():
    processor = LLMEpisodeMemoryProcessor(
        client=LabelMemoryClient(),
        persona="frontier_scribe",
    )

    memory = processor.process_episode({
        "episode": 6,
        "scenario_id": "settler_race",
        "chosen_style": "expansion",
        "score_delta": 4.0,
        "objective_id": "peaceful_expansion",
    })

    assert ":" not in memory["memory_text"].split(".", 1)[0]
    assert memory["diversity_flags"] == ["label_format_rewrite"]
    assert memory["facets"]["rewrite_reason"] == "memory_text looked schema-formatted"


def test_llm_memory_processor_feeds_prior_memory_into_next_prompt():
    client = FakeClient()
    processor = LLMEpisodeMemoryProcessor(client=client, persona="frontier_scribe")

    processor.process_episode({
        "episode": 0,
        "scenario_id": "settler_race",
        "chosen_style": "expansion",
        "score_delta": 3.0,
        "objective_id": "peaceful_expansion",
    })
    second = processor.process_episode({
        "episode": 1,
        "scenario_id": "settler_race",
        "chosen_style": "science",
        "score_delta": 1.0,
        "objective_id": "peaceful_expansion",
    })

    assert len(client.messages) == 2
    prompt = client.messages[-1][-1]["content"]
    assert "The council keeps the frontier wide but watched." in prompt
    assert second["lineage_before"]["episodes"] == 1
    assert second["lineage_after"]["doctrine_counts"] == {"expansion": 1, "science": 1}


def test_llm_memory_processor_diversifies_near_duplicate_memory_text():
    processor = LLMEpisodeMemoryProcessor(
        client=RepeatingClient(),
        persona="frontier_scribe",
    )

    first = processor.process_episode({
        "episode": 0,
        "scenario_id": "settler_race",
        "chosen_style": "expansion",
        "score_delta": 3.0,
        "objective_id": "peaceful_expansion",
    })
    second = processor.process_episode({
        "episode": 1,
        "scenario_id": "settler_race",
        "chosen_style": "expansion",
        "score_delta": 3.0,
        "objective_id": "peaceful_expansion",
        "sim_details": {
            "quest": {"components": {"city_gain": 2}},
        },
    })

    assert first["memory_text"] == "Ada repeats settlement growth while staying peaceful."
    assert second["memory_text"] != first["memory_text"]
    assert "peaceful_expansion" not in second["memory_text"]
    assert second["diversity_flags"] == ["near_duplicate_rewrite"]
    assert second["facets"]["repeat_count_before"] == 1


def test_llm_memory_processor_compacts_overlong_memory_text():
    processor = LLMEpisodeMemoryProcessor(
        client=LongMemoryClient(),
        persona="frontier_scribe",
    )

    memory = processor.process_episode({
        "episode": 4,
        "scenario_id": "settler_race",
        "chosen_style": "expansion",
        "score_delta": 6.5,
        "objective_id": "peaceful_expansion",
        "sim_details": {
            "quest": {"components": {
                "city_gain": 2,
                "aggressive_military_events": 0,
            }},
        },
    })

    assert len(memory["memory_text"].split()) <= 45
    assert memory["diversity_flags"] == ["overlong_compaction"]
    assert "6.5" in memory["memory_text"]
    assert memory["facets"]["rewrite_reason"] == "memory_text exceeded 45 words"


def test_llm_memory_processor_uses_text_reflection_after_json_failure():
    processor = LLMEpisodeMemoryProcessor(
        client=BrokenJsonTextClient(),
        persona="frontier_scribe",
    )

    memory = processor.process_episode({
        "episode": 2,
        "chosen_style": "expansion",
        "score_delta": 4.0,
        "objective_id": "peaceful_expansion",
    })

    assert memory["source"] == "ollama_text_after:ValueError"
    assert "settlement momentum" in memory["memory_text"]


def test_llm_memory_processor_replaces_ungrounded_conquest_claims():
    processor = LLMEpisodeMemoryProcessor(
        client=UngroundedTextClient(),
        persona="iron_chancellor",
    )

    memory = processor.process_episode({
        "episode": 3,
        "chosen_style": "expansion",
        "score_delta": 4.0,
        "objective_id": "peaceful_expansion",
        "sim_details": {
            "quest": {"components": {"aggressive_military_events": 0}},
        },
    })

    assert memory["source"].startswith("grounded_fallback_after:")
    assert "seized" not in memory["memory_text"].lower()
    assert memory["grounding_flags"] == ["seized", "conquest"]


def test_llm_memory_processor_replaces_fractional_city_claims():
    processor = LLMEpisodeMemoryProcessor(
        client=FractionalCityClient(),
        persona="frontier_scribe",
    )

    memory = processor.process_episode({
        "episode": 5,
        "chosen_style": "expansion",
        "score_delta": 4.0,
        "objective_id": "peaceful_expansion",
        "sim_details": {
            "quest": {"components": {
                "settle_city_events": 2,
                "aggressive_military_events": 0,
            }},
        },
    })

    assert memory["source"].startswith("grounded_fallback_after:")
    assert "4.5 cities" not in memory["memory_text"].lower()
    assert memory["grounding_flags"] == ["fractional_city_claim"]


def test_deterministic_memory_processor_still_varies_by_outcome():
    processor = DeterministicEpisodeMemoryProcessor("iron_chancellor")

    helped = processor.process_episode({
        "chosen_style": "military",
        "score_delta": 2.0,
        "objective_id": "conquest_expansion",
    })
    costly = processor.process_episode({
        "chosen_style": "expansion",
        "score_delta": -2.0,
        "objective_id": "peaceful_expansion",
    })

    assert helped["emotional_tone"] == "reinforced"
    assert costly["emotional_tone"] == "cautious"
    assert helped["memory_text"] != costly["memory_text"]
    assert helped["lineage_after"]["episodes"] == 1
    assert costly["lineage_before"]["episodes"] == 1
