# Delegation Rules

Owns agent-local decisions about whether to call subagents or process context
directly.

Current implementation file:

- `../delegation.py`: rule-based and optional learned delegation policy bridge.

The leader narrows the agenda. The active LLM agent still chooses which child
subagents to call from its scoped context. Missing learned policies must fall
back visibly through metrics.
