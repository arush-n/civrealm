# Validation Docs

Validation docs describe falsifiable checks, not just successful test commands.

Core proof surfaces:

- Information-flow summaries prove shared state reached agents.
- Handoff summaries prove responsibility moved through the correct chain.
- Agent-design audits prove roles/sources match the intended architecture.
- Smoke validators prove selected env actions are legal.

Passing unit tests is necessary but not enough. A useful trace should show that
the civilization acted coherently over multiple turns.

Canonical validation notes:

- `agent_civ_arena.md`: controlled civ-vs-civ arena validation.
- `architecture_audit.md`: current architecture audit and known gaps.
- `engine_wiring_audit.md`: proof that advisor outputs affect task boards,
  tensor context, diplomacy metadata, and action traces rather than remaining
  semantic-only reports.
- `mechanistic_validation_framework.md`: trace-level falsification checks.
