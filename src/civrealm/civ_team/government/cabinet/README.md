# Cabinet Layer

Owns the middle layer between the leader and specialist advisors.

Current implementation files:

- `../cabinet.py`: department definitions and `GovernmentPlan`/`GovernmentCall` contracts.
- `../orchestrator.py`: leader scoring and department/subdepartment selection.

Cabinet code should answer which department is relevant, why it was called, and
which executor roles receive the resulting context. It should not choose exact
Freeciv action strings.
