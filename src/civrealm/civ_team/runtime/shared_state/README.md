# Shared State

Owns the data structures that pass information between agents without allowing
sideways mutation of unrelated state.

Current implementation files:

- `../blackboard.py`: central shared state, traces, handoffs, memory snapshots, and society lifecycle.
- `../interaction.py`: Pydantic-style action/proposal/decision contracts.
- `../memory.py`: scoped in-memory agent memory store.
- `../state_summary.py`: compact Freeciv observation and legal-action summaries.
- `architecture/information_flow.py`: typed signal bus for env, goal, advisor, and proposal messages.
- `architecture/handoff.py`: directed responsibility-transfer ledger.

State additions must define an owner, reader contract, trace surface, and test.
