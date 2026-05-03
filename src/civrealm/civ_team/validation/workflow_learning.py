"""Run controlled scenarios repeatedly to validate memory-driven adaptation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from civrealm.civ_team.envs.civ_arena import (
    MultiCivArenaEnv,
    ScriptedArenaCivAgent,
    make_arena_scenario,
)
from civrealm.civ_team.envs.quests import evaluate_arena_quest
from civrealm.civ_team.llm.memory_reflector import LLMEpisodeMemoryProcessor
from civrealm.civ_team.runtime.observability.narration import NeutralScribe
from civrealm.civ_team.train.workflow_memory import (
    WorkflowEpisodicMemory,
    reflection_rows_from_memory,
)
from civrealm.civ_team.validation.workflow_scenarios import _arena_metrics


def run_learning_probe(*,
                       scenario_id: str = "border_war",
                       opponent_style: str = "military",
                       episodes: int = 6,
                       turns: int = 8,
                       controlled_civ: int = 0,
                       objective_id: str = "score_delta",
                       memory: Optional[WorkflowEpisodicMemory] = None,
                       memory_processor: Optional[Any] = None,
                       out: Optional[str | Path] = None,
                       reflection_out: Optional[str | Path] = None) -> Dict[str, Any]:
    memory = memory or WorkflowEpisodicMemory(memory_processor=memory_processor)
    if memory_processor is not None and memory.memory_processor is None:
        memory.memory_processor = memory_processor
    episode_reports = []
    first_observation: Optional[Mapping[str, Any]] = None
    for episode in range(max(1, int(episodes))):
        env = MultiCivArenaEnv(make_arena_scenario(scenario_id, max_turns=turns))
        observations, _info = env.reset()
        first_observation = first_observation or observations[controlled_civ]
        chosen_style = memory.choose_style(
            observations[controlled_civ],
            scenario_id=scenario_id,
            controlled_civ=controlled_civ,
        )
        decision_memory = dict(memory.decision_log[-1])
        agents = {
            controlled_civ: ScriptedArenaCivAgent(
                chosen_style,
                source=f"memory:{scenario_id}:{episode}:{chosen_style}",
            ),
            1 - controlled_civ: ScriptedArenaCivAgent(
                opponent_style,
                source=f"opponent:{opponent_style}",
            ),
        }
        trace = env.rollout(agents, max_turns=turns)
        metrics = _arena_metrics(env, trace)
        scores = metrics.get("final_scores", {})
        raw_score_delta = (
            float(scores.get(controlled_civ, 0.0))
            - float(scores.get(1 - controlled_civ, 0.0))
        )
        quest = evaluate_arena_quest(
            metrics,
            trace,
            observations[controlled_civ],
            controlled_civ=controlled_civ,
            objective_id=objective_id,
        )
        metrics["raw_score_delta"] = raw_score_delta
        metrics["quest"] = quest
        score_delta = float(quest["reward"])
        sim_details = _sim_details(metrics, observations[controlled_civ])
        memory.record_episode(
            scenario_id=scenario_id,
            controlled_civ=controlled_civ,
            chosen_style=chosen_style,
            opponent_styles={1 - controlled_civ: opponent_style},
            score_delta=score_delta,
            sim_details=sim_details,
            memory_reads=decision_memory.get("memory_reads", []),
            reasoning_summary=decision_memory.get("reasoning_summary", {}),
            memory_write=decision_memory.get("memory_write", {}),
        )
        episode_reports.append({
            "episode": episode,
            "objective_id": objective_id,
            "chosen_style": chosen_style,
            "score_delta": score_delta,
            "raw_score_delta": raw_score_delta,
            "memory_reads": decision_memory.get("memory_reads", []),
            "reasoning_summary": decision_memory.get("reasoning_summary", {}),
            "memory_write": decision_memory.get("memory_write", {}),
            "metrics": metrics,
        })

    post_training_style = memory.choose_style(
        first_observation or {},
        scenario_id=scenario_id,
        controlled_civ=controlled_civ,
    )
    chosen_styles = [row["chosen_style"] for row in episode_reports]
    best_observed = memory.best_observed_style(scenario_id, controlled_civ)
    score_by_style = memory.snapshot()["summary"]
    changed = len(set(chosen_styles)) > 1
    learned_best = post_training_style == best_observed
    sim_detail_complete = all(
        _has_required_sim_details(record.sim_details)
        for record in memory.records
    )
    reasoning_recorded = all(
        record.reasoning_summary.get("rationale")
        and record.memory_write.get("type") == "decision_reasoning"
        for record in memory.records
    )
    memory_read_after_first = all(
        len(row.get("memory_reads", [])) > 0
        for row in episode_reports[1:]
    )
    quest_recorded = all(
        row.get("metrics", {}).get("quest", {}).get("objective_id") == objective_id
        for row in episode_reports
    )
    report = {
        "kind": "civteam.workflow_learning_probe.v1",
        "scenario_id": scenario_id,
        "opponent_style": opponent_style,
        "objective_id": objective_id,
        "episodes": len(episode_reports),
        "turns": turns,
        "episode_reports": episode_reports,
        "chosen_styles": chosen_styles,
        "unique_styles": sorted(set(chosen_styles)),
        "post_training_style": post_training_style,
        "best_observed_style": best_observed,
        "score_by_style": score_by_style,
        "memory": memory.snapshot(),
        "memory_processor": _processor_summary(memory.memory_processor),
        "checks": {
            "memory_records_match_episodes": len(memory.records) == len(episode_reports),
            "decisions_changed_over_time": changed,
            "post_training_chooses_best_observed": learned_best,
            "sim_details_recorded": sim_detail_complete,
            "reasoning_memory_written": reasoning_recorded,
            "memory_read_after_first_episode": memory_read_after_first,
            "quest_reward_recorded": quest_recorded,
        },
    }
    required_checks = set(report["checks"])
    if objective_id != "score_delta":
        required_checks.discard("decisions_changed_over_time")
    report["required_checks"] = sorted(required_checks)
    report["ok"] = all(report["checks"][key] for key in required_checks)
    report["narrative"] = NeutralScribe().narrate_learning_report(report)
    if out is not None:
        _write_json(out, report)
    if reflection_out is not None:
        _write_jsonl(reflection_out, reflection_rows_from_memory(memory))
    return report


def _sim_details(metrics: Mapping[str, Any],
                 first_observation: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "first_observation": first_observation,
        "event_counts": metrics.get("event_counts", {}),
        "action_counts_by_role": metrics.get("action_counts_by_role", {}),
        "role_coverage": metrics.get("role_coverage", {}),
        "relations": metrics.get("relations", {}),
        "final_scores": metrics.get("final_scores", {}),
        "final_civs": metrics.get("final_civs", {}),
        "raw_score_delta": metrics.get("raw_score_delta"),
        "quest": metrics.get("quest", {}),
    }


def _has_required_sim_details(details: Mapping[str, Any]) -> bool:
    required = {
        "first_observation",
        "event_counts",
        "relations",
        "final_scores",
        "final_civs",
        "quest",
    }
    return required.issubset(details)


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _write_jsonl(path: str | Path, rows) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")


def _processor_summary(processor: Any) -> Dict[str, Any]:
    if processor is None:
        return {"enabled": False}
    persona = getattr(processor, "persona", None)
    cfg = getattr(getattr(processor, "client", None), "cfg", None)
    return {
        "enabled": True,
        "type": type(processor).__name__,
        "persona": persona.as_dict() if hasattr(persona, "as_dict") else None,
        "model": getattr(cfg, "model", None),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-id", default="border_war")
    parser.add_argument("--opponent-style", default="military")
    parser.add_argument("--objective-id", default="score_delta")
    parser.add_argument("--llm-memory", action="store_true")
    parser.add_argument("--memory-persona", default="frontier_scribe")
    parser.add_argument("--memory-model", default=None)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--out", default="traces/runs/workflows/workflow_learning_over_time.json")
    parser.add_argument("--reflection-out",
                        default="traces/runs/workflows/workflow_learning_reflection_memory.jsonl")
    args = parser.parse_args()
    if args.memory_model:
        import os

        os.environ["CIVTEAM_OLLAMA_MEMORY_MODEL"] = args.memory_model
    processor = (
        LLMEpisodeMemoryProcessor(persona=args.memory_persona)
        if args.llm_memory else None
    )
    report = run_learning_probe(
        scenario_id=args.scenario_id,
        opponent_style=args.opponent_style,
        objective_id=args.objective_id,
        episodes=args.episodes,
        turns=args.turns,
        memory_processor=processor,
        out=args.out,
        reflection_out=args.reflection_out,
    )
    print(json.dumps(report, indent=2, default=str))
    if not report["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
