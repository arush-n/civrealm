"""Bundle low-compute executor training across multiple CivTeam roles."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

from civrealm.civ_team.train.arena_executor import (
    ArenaExecutorTrainConfig,
    train_arena_executor,
)


@dataclass(frozen=True)
class ArenaProgramPlan:
    role: str
    scenario_id: str
    objective_id: str
    teammate_style: str = "balanced"
    opponent_style: str = "balanced"


@dataclass(frozen=True)
class ArenaTrainingProgramConfig:
    plans: Sequence[ArenaProgramPlan] = (
        ArenaProgramPlan("engineer", "settler_race", "peaceful_expansion"),
        ArenaProgramPlan("governor", "settler_race", "peaceful_expansion"),
        ArenaProgramPlan("military", "border_war", "conquest_expansion",
                         teammate_style="military",
                         opponent_style="balanced"),
    )
    episodes: int = 20
    max_turns: int = 8
    epsilon: float = 0.20
    seed: int = 11


def run_arena_training_program(cfg: ArenaTrainingProgramConfig) -> Dict[str, Any]:
    reports: Dict[str, Dict[str, Any]] = {}
    summaries = []
    for index, plan in enumerate(cfg.plans):
        result = train_arena_executor(ArenaExecutorTrainConfig(
            role=plan.role,
            scenario_id=plan.scenario_id,
            objective_id=plan.objective_id,
            teammate_style=plan.teammate_style,
            opponent_style=plan.opponent_style,
            episodes=cfg.episodes,
            max_turns=cfg.max_turns,
            epsilon=cfg.epsilon,
            seed=cfg.seed + index,
        ))
        reports[plan.role] = result
        summaries.append({
            "role": plan.role,
            "objective_id": plan.objective_id,
            "mean_return": result["mean_return"],
            "eval_mean_return": result["evaluation"]["mean_return"],
            "best_action": _best_learned_action(result),
            "dominant_eval_action": _top_action(result["evaluation"]["action_counts"]),
            "ok": result["ok"],
        })
    ranking = sorted(
        summaries,
        key=lambda row: (float(row["eval_mean_return"]), float(row["mean_return"])),
        reverse=True,
    )
    return {
        "kind": "civteam.arena_training_program.v1",
        "config": _cfg_dict(cfg),
        "roles": reports,
        "summary": summaries,
        "ranking": [row["role"] for row in ranking],
        "ok": bool(reports) and all(row["ok"] for row in summaries),
    }


def write_program_report(path: str | Path, report: Mapping[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


def _cfg_dict(cfg: ArenaTrainingProgramConfig) -> Dict[str, Any]:
    return {
        "plans": [
            {
                "role": plan.role,
                "scenario_id": plan.scenario_id,
                "objective_id": plan.objective_id,
                "teammate_style": plan.teammate_style,
                "opponent_style": plan.opponent_style,
            }
            for plan in cfg.plans
        ],
        "episodes": cfg.episodes,
        "max_turns": cfg.max_turns,
        "epsilon": cfg.epsilon,
        "seed": cfg.seed,
    }


def _top_action(counts: Mapping[str, Any]) -> str:
    if not counts:
        return ""
    return max(counts, key=lambda key: float(counts[key]))


def _best_learned_action(result: Mapping[str, Any]) -> str:
    rows = ((result.get("policy") or {}).get("q_rows") or [])
    if not rows:
        return _top_action((result.get("evaluation") or {}).get("action_counts") or {})
    best = max(rows, key=lambda row: float(row.get("q", 0.0)))
    action = best.get("action") or []
    return str(action[0]) if action else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--epsilon", type=float, default=0.20)
    parser.add_argument("--out", default="traces/training/arena_training_program.json")
    args = parser.parse_args()
    report = run_arena_training_program(ArenaTrainingProgramConfig(
        episodes=args.episodes,
        max_turns=args.turns,
        epsilon=args.epsilon,
    ))
    write_program_report(args.out, report)
    print(json.dumps(report, indent=2, default=str))
    if not report["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
