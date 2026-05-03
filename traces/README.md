# CivTeam Trace Artifacts

This directory is for generated runtime evidence, not source-of-truth code.
Large JSON/JSONL outputs are ignored by git and should be regenerated from the
commands documented in `docs/advanced_materials/civ_team`.

Suggested layout:

- `benchmarks/`: multi-seed comparison runs and promotion reports.
- `training/`: teacher traces, behavior-cloning reports, PPO smoke outputs.
- `runs/`: ad hoc model-only, government-hybrid, and live env runs.
- `long_runs/`: expensive long-horizon LLM/tensor experiments.
- `parallel/`: Ray/parallel-env smoke and benchmark outputs.
- `diagnostics/`: import timing, flaw audits, console logs, and one-off probes.

Keep only small README/index files under version control. Do not commit raw
action traces, thought logs, checkpoints, or generated reports unless a test
explicitly needs a tiny fixture.
