"""Validate that persona-conditioned memory processors create divergent councils."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from civrealm.civ_team.llm.memory_reflector import (
    DeterministicEpisodeMemoryProcessor,
    LLMEpisodeMemoryProcessor,
)
from civrealm.civ_team.validation.workflow_learning import run_learning_probe


@dataclass(frozen=True)
class PersonaDivergenceConfig:
    personas: Sequence[str] = ("frontier_scribe", "merchant_senate", "iron_chancellor")
    scenario_id: str = "balanced_duel"
    objective_id: str = "peaceful_expansion"
    opponent_style: str = "balanced"
    episodes: int = 4
    turns: int = 8
    use_llm_memory: bool = False


def run_persona_divergence(cfg: PersonaDivergenceConfig) -> Dict[str, Any]:
    reports = {}
    for persona in cfg.personas:
        processor = (
            LLMEpisodeMemoryProcessor(persona=persona)
            if cfg.use_llm_memory else
            DeterministicEpisodeMemoryProcessor(persona=persona)
        )
        report = run_learning_probe(
            scenario_id=cfg.scenario_id,
            opponent_style=cfg.opponent_style,
            objective_id=cfg.objective_id,
            episodes=cfg.episodes,
            turns=cfg.turns,
            memory_processor=processor,
        )
        reports[persona] = {
            "ok": report["ok"],
            "chosen_styles": list(report["chosen_styles"]),
            "post_training_style": report["post_training_style"],
            "first_memory_text": _first_memory_text(report),
            "unique_memory_texts": _unique_memory_texts(report),
        }
    first_styles = {persona: row["chosen_styles"][0] for persona, row in reports.items()}
    post_styles = {persona: row["post_training_style"] for persona, row in reports.items()}
    return {
        "kind": "civteam.persona_divergence_report.v1",
        "config": cfg.__dict__,
        "personas": reports,
        "divergence": {
            "distinct_first_styles": len(set(first_styles.values())),
            "distinct_post_styles": len(set(post_styles.values())),
            "distinct_first_memories": len({
                row["first_memory_text"] for row in reports.values()
                if row["first_memory_text"]
            }),
        },
        "ok": all(row["ok"] for row in reports.values())
        and len(set(first_styles.values())) > 1,
    }


def write_persona_report(path: str | Path, report: Mapping[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


def _first_memory_text(report: Mapping[str, Any]) -> str:
    records = ((report.get("memory") or {}).get("records") or [])
    if not records:
        return ""
    return str((records[0].get("agent_memory") or {}).get("memory_text", ""))


def _unique_memory_texts(report: Mapping[str, Any]) -> int:
    records = ((report.get("memory") or {}).get("records") or [])
    return len({
        str((row.get("agent_memory") or {}).get("memory_text", ""))
        for row in records
        if (row.get("agent_memory") or {}).get("memory_text")
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-id", default="balanced_duel")
    parser.add_argument("--objective-id", default="peaceful_expansion")
    parser.add_argument("--opponent-style", default="balanced")
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--llm-memory", action="store_true")
    parser.add_argument("--out", default="traces/diagnostics/persona_divergence.json")
    args = parser.parse_args()
    report = run_persona_divergence(PersonaDivergenceConfig(
        scenario_id=args.scenario_id,
        objective_id=args.objective_id,
        opponent_style=args.opponent_style,
        episodes=args.episodes,
        turns=args.turns,
        use_llm_memory=args.llm_memory,
    ))
    write_persona_report(args.out, report)
    print(json.dumps(report, indent=2, default=str))
    if not report["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
