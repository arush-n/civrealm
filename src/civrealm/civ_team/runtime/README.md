# Runtime Boundary Map

This folder documents the live CivTeam runtime boundaries. It is intentionally
documentation-first: the current Python modules remain at stable import paths
until a dedicated import migration is worth the churn.

Use these subfolders as the ownership map for root-level runtime files:

- `control_loop/`: `civ_team.py`, `coordinator.py`, `arbiter.py`, and proposal arbitration.
- `shared_state/`: `blackboard.py`, `memory.py`, `interaction.py`, and state summaries.
- `entrypoints/`: `run_team.py`, `run_arena.py`, and command-line execution paths.
- `observability/`: `narration.py`, `smoke_validator.py`, trace surfaces, and public thought logs.
- `domain_model/`: `foreign_relations.py`, Freeciv-facing state normalization, and world facts.

New runtime code should start in the narrowest existing implementation package
where possible. If it must remain root-level, document the reason here.
