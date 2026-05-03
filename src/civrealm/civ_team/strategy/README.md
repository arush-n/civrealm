# CivTeam Strategy

This package holds strategic helpers that are cheaper than training but richer
than one-off heuristics.

- `early_game.py`: opening plans, phase detection, and lightweight opening
  evolution from trace/outcome memory.
- `environment_explainer.py`: compact phase/pressure/risk frames for small
  LLMs and tensor executors.
- `task_board.py`: future-oriented tasks that connect government/LLM doctrine
  to focused tensor executors without selecting exact Freeciv actions.
- `emergent.py`: memory-backed strategic directives that evolve from outcome
  traces without updating LLM weights.
- `planning_memory.py`: strategist-owned world deltas and doctrine journal with
  decay so LLM plans persist without prompt bloat.
- `planning_ledger.py`: explicit milestones and commitment revocation support
  for long-horizon plan checkpoints.

Strategic helpers should produce compact context for LLM agents and stable
signals for tensor executors.

Design note: `docs/advanced_materials/civ_team/strategy/early_game_strategy.md`.
