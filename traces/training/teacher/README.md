# Canonical Teacher Traces

This folder stores live teacher traces used for executor imitation. The
canonical set should be small, named, and reproducible enough that BC/PPO
reports can explain exactly what behavior was learned.

## Current Canonical Set

Use these for the next BC executor candidate:

- `teacher_heuristic_4civ_100step_antibacktrack_actions.jsonl`
- `teacher_heuristic_4civ_100step_antibacktrack_b_actions.jsonl`
- `teacher_heuristic_4civ_100step_antibacktrack_c_actions.jsonl`

Rationale:

- All three are successful 4-civ heuristic teacher runs.
- Anti-backtrack suppression reduces repeated movement noise before imitation.
- The combined set currently yields 197 legal executor examples after filtering:
  149 engineer examples and 48 governor examples.
- Coverage is still early-game weighted, so this set is suitable for bootstrap
  executor imitation, not final strategic strength claims.

## Non-Canonical Inputs

- `teacher_heuristic_4civ_60step_*` remains a small historical smoke dataset.
- `teacher_heuristic_4civ_100step_actor_context_*` is useful for diagnostics,
  but produced weaker growth and fewer governor examples than the anti-backtrack
  set.

Do not train promoted runtime defaults from non-canonical traces unless a new
promotion report explicitly records why the input set changed.
