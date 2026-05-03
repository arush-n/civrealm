# Training Docs

Training docs should stay connected to the agent hierarchy:

- Brain-level tasks train goal or strategy selection.
- Executor-level tasks train legal action selection under commands.
- Extracted Freeciv slices test real env surfaces cheaply.
- Arena environments test civ-vs-civ behavior without Docker.

The current default is observational validation first, training second.

Canonical training documents:

- `dynamic_multiagent_plan.md`: six-step plan for agent-local state, persona,
  delegation learning, benchmarks, tensor executor improvement, and LLM memory.
