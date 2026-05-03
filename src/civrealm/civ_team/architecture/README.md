# CivTeam Architecture Contracts

This package is the source-of-truth for boundaries between agents.

- `agent_design.py`: which agents exist, whether they are LLM/tensor/advisor/system, and which Freeciv surfaces they touch.
- `identity.py`: the shared civilization identity that all councils inherit.
- `agent_state.py`: private per-agent working state derived from scoped
  contexts, delegation decisions, reports, and selected actions.
- `persona.py`: projection from stable offices/holders into bounded role
  persona inputs for prompts and policies.
- `ecosystem.py`: office holders, jurisdictions, macro-only voting, bounded
  personalities, faction pressure, and succession.
- `council_router.py`: converts live `GoalVector` replans into council votes,
  routed goals, and macro handoffs to acting roles.
- `../government/`: president/dictator/leader plus cabinet departments that
  decide which advisors and executors are called for the current decision surface.
- `ownership.py`: which role owns each env control surface and where intersections are allowed.
- `source_governance.py`: when LLM, tensor, heuristic, and utility proposal
  sources may reach the arbiter.
- `information_flow.py`: how shared state moves through typed channels.
- `handoff.py`: directed responsibility transfers such as `role -> arbiter` and `arbiter -> env`.

The runtime loop imports these contracts, but the contracts do not depend on the
runtime roles. That keeps the design auditable and prevents architectural drift.
