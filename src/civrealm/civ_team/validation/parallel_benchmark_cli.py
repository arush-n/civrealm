"""CLI for Ray-backed CivTeam benchmark matrices."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from civrealm.civ_team.validation.parallel_benchmark import (
    ParallelBenchmarkConfig,
    build_run_specs,
    run_parallel_specs,
)
from civrealm.civ_team.validation.parallel_summary import aggregate_reports


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", action="append", dest="modes", default=None)
    parser.add_argument("--seed", action="append", dest="seeds", type=int, default=None)
    parser.add_argument("--civs", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--parallelism", type=int, default=2)
    parser.add_argument("--out-dir", default="traces/parallel/runs")
    parser.add_argument("--prefix", default="parallel_civteam")
    parser.add_argument("--out", default="traces/parallel/parallel_civteam_summary.json")
    parser.add_argument("--no-ray", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-heuristic-fallback", action="store_true")
    parser.add_argument("--no-llm-every-step", action="store_true")
    parser.add_argument("--print-every", type=int, default=25)
    parser.add_argument(
        "--username-prefix",
        default=os.getenv("CIVTEAM_PAR_USER", "civteampar"),
    )
    args = parser.parse_args()

    cfg = ParallelBenchmarkConfig(
        modes=args.modes or ParallelBenchmarkConfig().modes,
        seeds=args.seeds or ParallelBenchmarkConfig().seeds,
        civs=args.civs,
        max_turns=args.max_turns,
        max_steps=args.max_steps,
        parallelism=args.parallelism,
        out_dir=args.out_dir,
        prefix=args.prefix,
        model_only=not args.allow_heuristic_fallback,
        llm_every_step=not args.no_llm_every_step,
        print_every=args.print_every,
        username_prefix=args.username_prefix,
    )
    specs = build_run_specs(cfg)
    if args.dry_run:
        payload = {
            "type": "parallel_civteam_dry_run",
            "config": cfg.model_dump(mode="json"),
            "specs": [spec.model_dump(mode="json") for spec in specs],
        }
    else:
        reports = run_parallel_specs(
            specs,
            parallelism=cfg.parallelism,
            use_ray=not args.no_ray,
        )
        payload = aggregate_reports(reports)
        payload["config"] = cfg.model_dump(mode="json")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
