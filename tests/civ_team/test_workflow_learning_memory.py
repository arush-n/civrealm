from civrealm.civ_team.llm.memory_reflector import DeterministicEpisodeMemoryProcessor
from civrealm.civ_team.train.workflow_memory import WorkflowEpisodicMemory
from civrealm.civ_team.validation.workflow_learning import run_learning_probe


class FakeEpisodeMemoryProcessor:
    persona = None

    def process_episode(self, payload):
        style = payload["chosen_style"]
        reward = float(payload["score_delta"])
        return {
            "type": "persona_episode_memory",
            "source": "fake_local_llm",
            "memory_kind": "chronicle",
            "memory_text": f"Our council remembers {style} with reward {reward:.1f}.",
            "lesson": f"{style} shifted the frontier.",
            "emotional_tone": "curious" if reward >= 0 else "uneasy",
            "salience": 0.75,
            "style_bias": {style: 0.09 if reward >= 0 else -0.09},
            "tags": ["fake_llm", style],
            "next_question": "Should the next council repeat this doctrine?",
        }


def test_workflow_memory_updates_with_sim_details_and_changes_decisions():
    report = run_learning_probe(
        scenario_id="border_war",
        opponent_style="military",
        episodes=6,
        turns=8,
    )

    assert report["ok"] is True
    assert report["checks"]["memory_records_match_episodes"] is True
    assert report["checks"]["sim_details_recorded"] is True
    assert report["checks"]["decisions_changed_over_time"] is True
    assert report["post_training_style"] == report["best_observed_style"]
    assert report["post_training_style"] == "military"
    assert report["checks"]["reasoning_memory_written"] is True
    assert report["checks"]["memory_read_after_first_episode"] is True
    assert len(report["unique_styles"]) > 1

    first = report["memory"]["records"][0]
    assert "first_observation" in first["sim_details"]
    assert "event_counts" in first["sim_details"]
    assert "final_civs" in first["sim_details"]
    assert first["reasoning_summary"]["memory_read_count"] == 0
    assert first["memory_write"]["type"] == "decision_reasoning"
    assert report["memory"]["records"][1]["reasoning_summary"]["memory_read_count"] > 0


def test_workflow_memory_uses_episode_outcomes_without_action_scripts():
    memory = WorkflowEpisodicMemory()
    observation = {
        "self": {"cities": 2, "military": 2.2, "settlers": 0},
        "opponents": {1: {"cities": 2, "military": 2.0, "relation": 0.0}},
    }

    first = memory.choose_style(
        observation,
        scenario_id="border_war",
        controlled_civ=0,
    )
    memory.record_episode(
        scenario_id="border_war",
        controlled_civ=0,
        chosen_style=first,
        opponent_styles={1: "military"},
        score_delta=-10.0,
        sim_details={
            "first_observation": observation,
            "event_counts": {"military": 1},
            "relations": {"0:1": -0.2},
            "final_scores": {0: 1.0, 1: 11.0},
            "final_civs": {},
        },
        reasoning_summary={"rationale": "synthetic bad first choice"},
        memory_write={"type": "decision_reasoning"},
    )
    second = memory.choose_style(
        observation,
        scenario_id="border_war",
        controlled_civ=0,
    )

    assert second != first
    assert "action_sequence" not in memory.snapshot()["records"][0]["sim_details"]
    assert memory.decision_log[-1]["memory_reads"]
    assert memory.decision_log[-1]["reasoning_summary"]["rationale"]


def test_workflow_memory_reads_persona_memory_from_processor():
    memory = WorkflowEpisodicMemory(memory_processor=FakeEpisodeMemoryProcessor())
    observation = {
        "self": {"cities": 1, "military": 0.8, "settlers": 2},
        "opponents": {1: {"cities": 1, "military": 0.8, "relation": 0.0}},
    }

    first = memory.choose_style(
        observation,
        scenario_id="settler_race",
        controlled_civ=0,
    )
    memory.record_episode(
        scenario_id="settler_race",
        controlled_civ=0,
        chosen_style=first,
        opponent_styles={1: "balanced"},
        score_delta=4.0,
        sim_details={
            "first_observation": observation,
            "event_counts": {"engineer": 1},
            "relations": {"0:1": 0.2},
            "final_scores": {0: 12.0, 1: 8.0},
            "final_civs": {},
            "quest": {"objective_id": "peaceful_expansion"},
        },
        reasoning_summary={"rationale": "synthetic first choice"},
        memory_write={"type": "decision_reasoning"},
    )
    memory.choose_style(
        observation,
        scenario_id="settler_race",
        controlled_civ=0,
    )

    record = memory.snapshot()["records"][0]
    read = memory.decision_log[-1]["memory_reads"][0]
    assert record["agent_memory"]["source"] == "fake_local_llm"
    assert record["agent_memory"]["memory_kind"] == "chronicle"
    assert "Our council remembers" in read["memory_text"]
    assert read["agent_memory"]["style_bias"]
    assert read["salience"] > 0.0


def test_personas_can_diverge_before_long_history_accumulates():
    observation = {
        "turn": 0,
        "self": {"cities": 1, "military": 1.0, "settlers": 1},
        "opponents": {1: {"cities": 1, "military": 1.0, "relation": 0.0}},
    }
    frontier = WorkflowEpisodicMemory(
        memory_processor=DeterministicEpisodeMemoryProcessor("frontier_scribe")
    )
    merchant = WorkflowEpisodicMemory(
        memory_processor=DeterministicEpisodeMemoryProcessor("merchant_senate")
    )

    frontier_style = frontier.choose_style(
        observation,
        scenario_id="balanced_duel",
        controlled_civ=0,
    )
    merchant_style = merchant.choose_style(
        observation,
        scenario_id="balanced_duel",
        controlled_civ=0,
    )

    assert frontier_style == "expansion"
    assert merchant_style == "diplomacy"
