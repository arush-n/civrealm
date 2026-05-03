# Context Splitting

Owns scoped state delivery from the government tree to each agent.

Current implementation file:

- `../context_splitter.py`: Pydantic context slices, jurisdictional fact keys,
  legal-action summaries, report cues, memory cues, and manual briefings.
- `../../memory.py`: shared memory store and relevance-ranked scoped retrieval
  used by abstract government/LLM agents.

Context splitting is the main defense against prompt overload and accidental
sideways coupling. New state fields need explicit department keys and tests.
