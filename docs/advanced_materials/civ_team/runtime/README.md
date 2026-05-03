# Runtime Docs

Runtime docs explain how the architecture executes inside a live CivTeam turn.

Main loop:

```text
CivTeam.act
  -> publish env/shared state
  -> Coordinator.gather
  -> role/advisor proposals
  -> Arbiter.pick
  -> one legal Freeciv action tuple
```

Swarm belongs only to LLM roles that need tool context and directed handoffs.
Tensor executors should receive compact state through the blackboard and policy
context instead of running expensive language orchestration.

Canonical runtime notes:

- `agentic_framework_review.md`: why we use lightweight in-process orchestration
  instead of a heavy framework by default.
- `handoff_system.md`: handoff validity and trace auditing.
- `interaction_contracts.md`: source labels, action tuple routing, and trace
  contracts.
