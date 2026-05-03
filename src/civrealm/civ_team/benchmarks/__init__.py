"""Benchmark entry points, scenarios, and aggregate metrics for CivTeam."""

from civrealm.civ_team.benchmarks.scenarios import SCENARIOS, Scenario

__all__ = [
    "TeamMetrics",
    "SCENARIOS",
    "Scenario",
    "run_benchmark",
    "BenchmarkResult",
]


def __getattr__(name):
    if name == "TeamMetrics":
        from civrealm.civ_team.benchmarks.metrics import TeamMetrics
        return TeamMetrics
    if name in {"run_benchmark", "BenchmarkResult"}:
        from civrealm.civ_team.benchmarks.suite import BenchmarkResult, run_benchmark
        return {"BenchmarkResult": BenchmarkResult, "run_benchmark": run_benchmark}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
