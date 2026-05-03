# CivTeam Minigame Proofs Of Concept

This folder records small minigame designs that exercise the interaction
between LLM roles, tensor policies, the arbiter, and the Freeciv environment.

The scenarios here are intentionally low-risk proof-of-concepts:

- They use existing built-in Freeciv minitasks as their source environments.
- They add CivTeam-specific reward and done overlays through
  `civrealm.civ_team.envs.custom_minigames`.
- They do not require new `.sav` files yet.
- They are designed to become scripted savegame scenarios later if the POC
  reward shape proves useful.

## Implemented POC Minigames

| ID | Primary Roles | Source Minitask | Goal |
|---|---|---|---|
| `settle_3_cities_30t_v1` | engineer, governor | `development_build_city` | Reach 3 cities by turn 30. |
| `survive_two_civ_attack_40t_v1` | military, diplomat | `battle_defend_city` | Preserve a city under pressure until turn 40. |
| `currency_by_turn_40_v1` | science, governor | `fullgame_50_turn_objectives` | Reach a Currency-related signal before turn 40. |

Legacy aliases still registered for compatibility:

- `speed_settle_v1`
- `defensive_hold_v1`
- `tech_dash_v1`

## Why These Three

`settle_3_cities_30t_v1`

- Tests Engineer/Governor coordination.
- Tensor agents choose unit/city actions.
- The LLM Strategist should bias expansion through `GoalVector`.

`survive_two_civ_attack_40t_v1`

- Tests Military urgency, sticky defensive actions, and arbiter priority.
- A later Diplomacy extension can reward ceasefire or treaty stabilization.

`currency_by_turn_40_v1`

- Tests Science/Governor coordination.
- The LLM Science role can choose tech, while Governor production affects the
  economy that makes research possible.

## Low-Compute Validation

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_minigame_registry.py
```

This validates IDs, source minitask names, curriculum wiring, reward/done
callability, and JSON spec sync without starting Docker or Freeciv.

## Next Step After Live Env Is Back

```powershell
.\.venv\Scripts\python.exe -m civrealm.civ_team.train.curriculum_runner --role engineer
```

The engineer easy stage now includes `settle_3_cities_30t_v1` in its custom
minigame pool.
