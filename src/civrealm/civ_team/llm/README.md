# LLM Agents

LLM modules are the "brain" layer. They should explain, plan, reflect, and
write memory, but they should not mutate Freeciv directly.

- `strategist_adapter.py`: turns game state into a high-level `GoalVector`.
- `diplomat_adapter.py`: proposes grounded diplomacy actions from legal options.
- `science_adapter.py`: proposes grounded science actions from legal options.
- `memory_reflector.py`: converts events into natural-language episodic memory.
- `schemas.py`: Pydantic contracts for LLM JSON outputs before they affect
  goals, diplomacy actions, or science choices.
- `runtime.py`: shared model/budget/client setup for all local Ollama adapters.
- `context_payload.py`: compact prompt payload containing agent-local state,
  office persona, scoped government context, and delegation state.
- `swarm_runtime.py`: low-cost subagent context and reports.
- `budget.py` and `resource_profile.py`: keep local LLM calls bounded.
- `strategist_turn_cache.py`: optional per-turn cache for every-step LLM
  tests where the same strategic state appears across multiple actor surfaces.
- `science_adapter.py` also supports `CIVTEAM_SCIENCE_TURN_CACHE=1` so repeated
  same-turn tech surfaces do not call the local model again.

Every LLM-facing decision must be visible in traces. If an LLM call fails, the
fallback reason should be recorded instead of silently becoming heuristic play.
