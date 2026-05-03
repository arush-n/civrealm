# Architecture Docs

Architecture docs should answer:

- Which agents exist and why?
- Which Freeciv surfaces do they own?
- What information may they read/write?
- What handoffs must be present for a valid action?
- How do traces falsify the design?

Primary source files:

- `src/civrealm/civ_team/architecture/agent_design.py`
- `src/civrealm/civ_team/architecture/ownership.py`
- `src/civrealm/civ_team/architecture/information_flow.py`
- `src/civrealm/civ_team/architecture/handoff.py`

Canonical architecture notes:

- `agent_and_subagent_design.md`: agent roles and Freeciv ownership.
- `agent_roster.md`: current full roster of government, LLM, advisor,
  tensor, fallback, router, and selector agents.
- `agent_tree.md`: parent/child routing tree for government departments,
  LLM swarm agents, diplomatic heads, and tensor executors.
- `architecture.md`: high-level CivTeam architecture.
- `civ_team_v2.md`: historical v2 design sketch.
- `design_theory_and_proofs.md`: formal design claims and proofs.
- `dynamic_society_government.md`: office-holder personalities, succession,
  public mood, ambition, and bounded society dynamics.
- `game_theory_configuration.md`: game-theory grounding.
- `hierarchical_interaction_framework.md`: leader/cabinet/executor hierarchy.
- `shared_state_information_flow.md`: scoped context and shared memory.
