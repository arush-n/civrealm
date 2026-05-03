# Entrypoints

Owns CLI-facing scripts and command paths.

Current implementation files:

- `../run_team.py`: live Freeciv team runner and trace writer.
- `../run_arena.py`: local arena/minigame runner.
- `validation/live_multiciv.py`: Docker/live multi-civ benchmark entrypoint.
- `validation/parallel_benchmark_cli.py`: parallel benchmark command entrypoint.

Entrypoints should only parse arguments, configure agents, run loops, and write
reports. Core behavior belongs in runtime, strategy, government, roles, train,
or validation modules.
