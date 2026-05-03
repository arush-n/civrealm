# CivTeam Profiling Traces

This folder is for profiling reports rather than training data. Generated JSON,
JSONL, heartbeat, and markdown outputs are ignored by default except this
README.

Run the current LLM optimization profile:

```powershell
.\.venv\Scripts\python.exe -m civrealm.civ_team.validation.llm_optimization_profile --execute
```

The command runs:

- A1 strategist cache baseline, 50 turns.
- A2 parallel subagent off/on, 25 turns each.
- A3 structured output off/on, 25 turns each.
- A4 few-shot bank off/on, 25 turns each.

It writes the decision table to `traces/profiling/llm_opts_2026_05.md`.
