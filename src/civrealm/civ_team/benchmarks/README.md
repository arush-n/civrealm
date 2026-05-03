# Benchmarks

Benchmarks define repeatable team configurations and score them against the same
environment interface.

- `scenarios.py`: named team builds such as heuristic, hybrid, trained,
  behavior-cloned executor, and government hybrid. Model-backed scenarios use
  `prefer_model` source governance so heuristics act only as explicit fallback
  on simple maintenance turns or when checkpoints are absent.
- `suite.py`: episode runner for comparing scenarios.
- `metrics.py`: aggregate growth and interaction metrics.
- `run_benchmark.py`: CLI entry point.

Use this package for comparisons, not for training. Training code belongs in
`civ_team/train`, while full Docker/live validation belongs in
`civ_team/validation`.
