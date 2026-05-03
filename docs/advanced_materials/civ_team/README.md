# CivTeam Design Notes

This folder organizes the CivTeam theory docs by implementation boundary.

- `architecture/`: contracts, agent design, handoffs, information flow.
- `runtime/`: how the live team loop, roles, and Swarm context execute.
- `strategy/`: environment explanation, opening plans, and low-compute emergent strategy learning.
- `training/`: curricula and low-compute training surfaces.
- `validation/`: smoke tests, trace audits, and proof artifacts.

Canonical docs live in this folder tree. Do not add root-level CivTeam docs.

## Consolidation Map

| Topic | Canonical Location |
|---|---|
| Dynamic multiagent training plan | `training/dynamic_multiagent_plan.md` |
| Early-game strategy | `strategy/early_game_strategy.md` |
| Emergent strategy learning | `strategy/emergent_strategy_learning.md` |
| LLM tuning over time | `llm_tuning_over_time.md` |
| Architecture contracts | `architecture/README.md` |
| Runtime contracts | `runtime/README.md` |
| Validation | `validation/README.md` |

## Generated Evidence

Large generated traces are organized under the repo-level `traces/` categories:

- `traces/benchmarks/`
- `traces/training/`
- `traces/runs/`
- `traces/long_runs/`
- `traces/parallel/`
- `traces/diagnostics/`

Keep docs and code in git; regenerate large JSON/JSONL trace payloads when
needed.
