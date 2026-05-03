# Architecture Theory

This package captures the contracts that make CivTeam a multiagent system
rather than a pile of policies.

## Core Split

```text
shared information flow = who can see which facts
handoff ledger = who owns responsibility now
ownership contract = who may touch which Freeciv surface
agent design registry = why each agent exists
ecosystem council = which office may debate which macro doctrine
succession = how agent holders change without replacing the civilization
goal router = how live strategy goals become council-approved macro directives
```

## Design Rules

- LLM agents handle sparse semantic decisions: strategy, diplomacy, science.
- Tensor agents handle repeated legal-action execution: units, cities, economy.
- Advisor subagents compress state and never emit env actions.
- System agents route and arbitrate; they do not invent domain facts.
- Council offices vote only on macro doctrine; they cannot emit env tuples.
- Tensor executor offices receive council handoffs but do not vote.
- Office holders may age out or lose legitimacy; successors inherit the office
  and shared identity but not the predecessor's private authority.
- Live `StrategistRole` replans pass through `council_router` before updating
  `blackboard.goals`; role executors receive `macro_directive` handoffs.

## Validation

Every architecture contract should have a trace audit:

- `agent_design.audit_trace_against_design`
- `handoff.summarize_handoffs`
- `information_flow.summarize_information_flow`
- `ownership.validate_proposal_ownership`
- `ecosystem.validate_ecosystem`
- `ecosystem.run_council_vote`

If a behavior cannot be audited, it is not yet architecture. It is just hope
wearing a fancy jacket.
