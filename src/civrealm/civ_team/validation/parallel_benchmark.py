"""Parallel CivTeam trace collection around the live_multiciv runner."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from civrealm.civ_team.validation.live_multiciv import run_live_multiciv


MODEL_MODES = {
    "bc_executor",
    "government_hybrid",
    "hybrid",
    "trained",
    "ollama_full",
    "ollama_strategist",
}


class ParallelRunSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: str
    seed: int
    index: int
    civs: int = 4
    max_turns: int = 8
    max_steps: int = 50
    maxplayers: int = 10
    username: str = "civteampar"
    print_every: int = 25
    server_timeout: int = 45
    begin_turn_timeout: int = 60
    wait_for_timeout: int = 60
    client_port: Optional[int] = None
    model_action_only: bool = False
    source_policy: str = "bootstrap"
    llm_every_step: bool = False
    allow_action_source: Optional[List[str]] = None
    trace_out: str
    growth_trace_out: str
    thought_log_out: Optional[str] = None
    llm_only_log_out: Optional[str] = None
    out: str


class ParallelBenchmarkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modes: List[str] = Field(default_factory=lambda: [
        "heuristic", "bc_executor", "government_hybrid",
    ])
    seeds: List[int] = Field(default_factory=lambda: [101, 202, 303])
    civs: int = 4
    max_turns: int = 8
    max_steps: int = 50
    parallelism: int = 2
    out_dir: str = "traces"
    prefix: str = "parallel_civteam"
    model_only: bool = True
    llm_every_step: bool = True
    print_every: int = 25
    username_prefix: str = "civteampar"


def build_run_specs(cfg: ParallelBenchmarkConfig) -> List[ParallelRunSpec]:
    """Expand a benchmark matrix into deterministic per-run specs."""
    specs: List[ParallelRunSpec] = []
    out_dir = Path(cfg.out_dir)
    index = 0
    for seed in cfg.seeds:
        for mode in cfg.modes:
            index += 1
            model_mode = mode in MODEL_MODES
            run_prefix = f"{cfg.prefix}_{mode}_seed{seed}_{cfg.max_steps}step"
            model_only = bool(cfg.model_only and model_mode)
            specs.append(ParallelRunSpec(
                mode=mode,
                seed=seed,
                index=index,
                civs=cfg.civs,
                max_turns=cfg.max_turns,
                max_steps=cfg.max_steps,
                username=f"{cfg.username_prefix}{index}",
                print_every=cfg.print_every,
                model_action_only=model_only,
                source_policy="model_only" if model_only else "bootstrap",
                llm_every_step=bool(cfg.llm_every_step and model_mode),
                trace_out=str(out_dir / f"{run_prefix}_actions.jsonl"),
                growth_trace_out=str(out_dir / f"{run_prefix}_growth.jsonl"),
                thought_log_out=(
                    str(out_dir / f"{run_prefix}_thoughts.jsonl")
                    if model_mode else None
                ),
                llm_only_log_out=(
                    str(out_dir / f"{run_prefix}_llm_only.jsonl")
                    if model_mode else None
                ),
                out=str(out_dir / f"{run_prefix}_report.json"),
            ))
    return specs


def run_parallel_specs(specs: Sequence[ParallelRunSpec],
                       *,
                       parallelism: int = 2,
                       use_ray: bool = True,
                       runner: Optional[Callable[[argparse.Namespace], Dict[str, Any]]] = None
                       ) -> List[Dict[str, Any]]:
    """Run specs in parallel when Ray is available; otherwise run sequentially."""
    runner = runner or run_live_multiciv
    if not specs:
        return []
    if not use_ray or parallelism <= 1:
        return [_run_spec_local(spec, runner=runner) for spec in specs]
    try:
        import ray
    except Exception:
        return [_run_spec_local(spec, runner=runner) for spec in specs]

    if not ray.is_initialized():
        ray.init(
            ignore_reinit_error=True,
            include_dashboard=False,
            num_cpus=max(1, int(parallelism)),
            num_gpus=0,
        )
    refs = [
        _run_spec_remote.options(num_cpus=1).remote(spec.model_dump(mode="json"))
        for spec in specs
    ]
    pending = list(refs)
    results: List[Dict[str, Any]] = []
    while pending:
        ready, pending = ray.wait(pending, num_returns=1)
        results.append(ray.get(ready[0]))
    return sorted(results, key=lambda row: (row.get("seed", 0), row.get("mode", "")))


def _run_spec_local(spec: ParallelRunSpec,
                    *,
                    runner: Callable[[argparse.Namespace], Dict[str, Any]]
                    ) -> Dict[str, Any]:
    Path(spec.out).parent.mkdir(parents=True, exist_ok=True)
    return runner(_namespace_from_spec(spec))


def _namespace_from_spec(spec: ParallelRunSpec) -> argparse.Namespace:
    data = spec.model_dump(mode="python")
    data["allow_action_source"] = data.pop("allow_action_source") or None
    data["print_thoughts"] = False
    return argparse.Namespace(**data)


def main() -> None:
    from civrealm.civ_team.validation.parallel_benchmark_cli import main as cli_main

    cli_main()


try:
    import ray

    @ray.remote
    def _run_spec_remote(spec_dict: Dict[str, Any]) -> Dict[str, Any]:
        return _run_spec_local(
            ParallelRunSpec.model_validate(spec_dict),
            runner=run_live_multiciv,
        )
except Exception:  # pragma: no cover - covered by sequential fallback.
    _run_spec_remote = None  # type: ignore[assignment]


if __name__ == "__main__":
    main()
