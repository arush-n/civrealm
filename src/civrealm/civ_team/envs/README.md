# CivTeam Environments

This folder contains low-compute environments and wrappers used before full
Freeciv training.

- `role_env.py`: train one role while teammates use CivTeam behavior.
- `hierarchical_training_env.py`: train executor roles under fixed brain commands.
- `extracted_freeciv.py`: replay real Freeciv decision surfaces from traces.
- `civ_arena.py`: small civ-vs-civ Markov-game arena.
- `civ_arena_training.py`: role and whole-civ training wrappers for the arena.

Full Freeciv remains the final validation target. These envs are for fast
mechanistic checks and curriculum warm starts.
