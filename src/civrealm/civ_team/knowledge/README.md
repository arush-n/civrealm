# CivTeam Knowledge

This folder contains grounded game-mechanic knowledge that agents can consume at
runtime. It is separate from strategy code: the data explains Freeciv mechanics,
while roles, government routing, and tensor policies decide what to do with that
knowledge.

- `freeciv_manual.py`: Pydantic knowledge cards with cited Freeciv manual
  references for each major role and advisor.
- Parent LLM agents receive one-layer subagent briefings so they know what each
  child planner is responsible for before delegating.
- Government context slices include a recipient-specific `manual_briefing`, so
  both LLM prompt tooling and tensor-facing scoped context can reference the
  same mechanics without copying the full manual.
