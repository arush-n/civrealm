"""Run low-compute agent-civ arena matches and write JSONL traces."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from civrealm.civ_team.envs.civ_arena import (
    MultiCivArenaEnv,
    ScriptedArenaCivAgent,
    make_arena_scenario,
    scenario_from_dict,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="balanced_duel",
                        help="built-in scenario id or path to a JSON spec")
    parser.add_argument("--civ-a", default="balanced",
                        help="style for civ 0: balanced/expansion/military/science/diplomacy")
    parser.add_argument("--civ-b", default="military",
                        help="style for civ 1: balanced/expansion/military/science/diplomacy")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--trace-out", default=None)
    args = parser.parse_args()

    scenario = _load_scenario(args.scenario, args.max_turns)
    env = MultiCivArenaEnv(scenario)
    trace = env.rollout({
        0: ScriptedArenaCivAgent(args.civ_a, source="civ_a"),
        1: ScriptedArenaCivAgent(args.civ_b, source="civ_b"),
    }, max_turns=args.max_turns)

    if args.trace_out:
        out = Path(args.trace_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            for record in trace:
                handle.write(json.dumps(record, default=str) + "\n")

    print(json.dumps({
        "scenario": scenario.scenario_id,
        "turns": len(trace),
        "final_scores": trace[-1]["scores"] if trace else {},
        "final_events": trace[-1]["events"] if trace else [],
    }, indent=2, default=str))


def _load_scenario(value: str, max_turns: int):
    path = Path(value)
    if path.exists():
        scenario = scenario_from_dict(json.loads(path.read_text(encoding="utf-8")))
        scenario.max_turns = max_turns
        return scenario
    return make_arena_scenario(value, max_turns=max_turns)


if __name__ == "__main__":
    main()
