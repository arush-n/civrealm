"""CLI entry point for the benchmark suite.

Examples:
    python -m civrealm.civ_team.benchmarks.run_benchmark
    python -m civrealm.civ_team.benchmarks.run_benchmark --scenarios heuristic ollama_strategist --episodes 3
"""
import argparse
import json

from civrealm.civ_team.benchmarks.suite import run_benchmark
from civrealm.civ_team.benchmarks.scenarios import SCENARIOS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="*", default=None,
                    help=f"choose from: {list(SCENARIOS.keys())}")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--out", default="civ_team_benchmark.json")
    ap.add_argument("--client-port", type=int, default=None)
    args = ap.parse_args()

    results = run_benchmark(
        scenario_names=args.scenarios,
        episodes=args.episodes,
        out_path=args.out,
        client_port=args.client_port,
    )
    summary = {k: v.aggregate for k, v in results.items()}
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
