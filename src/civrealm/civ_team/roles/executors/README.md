# Executor Roles

Owns low-level env-facing tensor or heuristic execution roles.

Current implementation files:

- `../military.py`: combat-capable unit actions.
- `../engineer.py`: settlers, workers, roads, improvements, and exploration.
- `../governor.py`: city production/actions.
- `../economy.py`: government and rate controls.
- `focused.py`: narrower tensor-agent identities such as
  `settlement_executor`, `worker_infrastructure_executor`,
  `city_growth_executor`, and `field_defense_executor`. These are trace and
  training identities under stable role names, not new Freeciv action shapes.

Executor roles are the "hands and wheels" of the system. They read goals and
advisor context, then propose legal Freeciv actions on owned control surfaces.
