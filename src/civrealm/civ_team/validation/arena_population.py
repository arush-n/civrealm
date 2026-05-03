"""Low-compute arena population league for multiagent style evaluation."""
from __future__ import annotations

import json
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

from civrealm.civ_team.envs.civ_arena import (
    MultiCivArenaEnv,
    ScriptedArenaCivAgent,
    make_arena_scenario,
)
from civrealm.civ_team.envs.quests import evaluate_arena_quest
from civrealm.civ_team.validation.workflow_scenarios import _arena_metrics


@dataclass(frozen=True)
class ArenaLeagueConfig:
    scenario_id: str = "settler_race"
    objective_id: str = "peaceful_expansion"
    styles: Sequence[str] = ("balanced", "expansion", "military", "science", "diplomacy")
    opponent_styles: Sequence[str] = ("balanced", "military")
    turns: int = 10


def run_arena_population_league(cfg: ArenaLeagueConfig) -> Dict[str, Any]:
    matches = []
    standings: Dict[str, Dict[str, float]] = {
        style: {"matches": 0, "quest_reward": 0.0, "raw_score_delta": 0.0}
        for style in cfg.styles
    }
    for style in cfg.styles:
        for opponent in cfg.opponent_styles:
            result = _run_match(cfg, style, opponent)
            matches.append(result)
            row = standings[style]
            row["matches"] += 1
            row["quest_reward"] += float(result["quest"]["reward"])
            row["raw_score_delta"] += float(result["quest"]["components"]["raw_score_delta"])
    for row in standings.values():
        count = max(1.0, row["matches"])
        row["mean_quest_reward"] = row["quest_reward"] / count
        row["mean_raw_score_delta"] = row["raw_score_delta"] / count
    ranking = sorted(
        standings,
        key=lambda style: standings[style]["mean_quest_reward"],
        reverse=True,
    )
    return {
        "kind": "civteam.arena_population_league.v1",
        "config": cfg.__dict__,
        "matches": matches,
        "standings": standings,
        "ranking": ranking,
        "ok": bool(matches),
    }


def write_league_report(path: str | Path, report: Mapping[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


def _run_match(cfg: ArenaLeagueConfig, style: str, opponent: str) -> Dict[str, Any]:
    env = MultiCivArenaEnv(make_arena_scenario(cfg.scenario_id, max_turns=cfg.turns))
    observations, _info = env.reset()
    first = observations[0]
    trace = env.rollout({
        0: ScriptedArenaCivAgent(style, source=f"league:{style}"),
        1: ScriptedArenaCivAgent(opponent, source=f"league_opponent:{opponent}"),
    }, max_turns=cfg.turns)
    metrics = _arena_metrics(env, trace)
    quest = evaluate_arena_quest(
        metrics,
        trace,
        first,
        controlled_civ=0,
        objective_id=cfg.objective_id,
    )
    return {
        "style": style,
        "opponent_style": opponent,
        "quest": quest,
        "event_counts": metrics.get("event_counts", {}),
        "final_civ": (metrics.get("final_civs") or {}).get("0", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-id", default="settler_race")
    parser.add_argument("--objective-id", default="peaceful_expansion")
    parser.add_argument("--styles", default="balanced,expansion,military,science,diplomacy")
    parser.add_argument("--opponent-styles", default="balanced,military")
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--out", default="traces/runs/arena/arena_population_league.json")
    args = parser.parse_args()
    report = run_arena_population_league(ArenaLeagueConfig(
        scenario_id=args.scenario_id,
        objective_id=args.objective_id,
        styles=tuple(_split(args.styles)),
        opponent_styles=tuple(_split(args.opponent_styles)),
        turns=args.turns,
    ))
    write_league_report(args.out, report)
    print(json.dumps(report, indent=2, default=str))
    if not report["ok"]:
        raise SystemExit(2)


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    main()
