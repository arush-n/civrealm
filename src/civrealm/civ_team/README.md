# CivTeam Runtime Package

`civ_team` implements a hierarchical civilization agent:

- LLM/council agents produce goals, doctrine, diplomacy, science focus, and
  memory-backed context.
- Tensor executor agents choose concrete legal Freeciv actions from the current
  decision surface.
- Source governance decides when model proposals may act and when fallback
  heuristics are allowed.
- Knowledge cards provide cited Freeciv manual grounding to each agent and
  one-layer subagent briefings to parent LLM agents.
- Validation code turns traces into falsifiable evidence instead of relying on
  superficial "tests passed" signals.

The public environment action remains the Freeciv tuple:

```text
(ctrl_type, actor_id, action_name)
```

Do not bypass that boundary. New agents should either publish shared state,
propose a legal action, or train/evaluate a policy that eventually proposes a
legal action through the same contract.

## Package Map

- `architecture/`: contracts, ownership, handoffs, information flow, identity,
  and society/persona state.
- `runtime/`: documentation map for the live control loop, shared state,
  entrypoints, observability, and domain-model boundaries.
- `government/`: leader, cabinet, context splitting, delegation, review, and
  political structure routing.
- `roles/`: env-facing actors and non-acting advisors.
- `llm/`: Ollama adapters, local swarm/tool context, schemas, budget, and memory
  reflection.
- `nn/`: tensor policy encoders and command/goal-conditioned policy code.
- `strategy/`: environment explanation, early-game openings, emergent strategy,
  and goal grounding.
- `envs/`: extracted Freeciv slices, arenas, quests, and role training envs.
- `train/`: BC, PPO, delegation, hierarchy, replay, and promotion code.
- `validation/`: smoke tests, benchmarks, thought logs, proof suites, and audits.
- `benchmarks/`: reusable benchmark scenario and metric definitions.

Keep new code in the narrowest package that owns the concept. Root-level modules
should remain stable runtime boundaries (`civ_team.py`, `blackboard.py`,
`coordinator.py`, `arbiter.py`, and small shared utilities).
