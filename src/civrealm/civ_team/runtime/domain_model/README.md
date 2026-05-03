# Domain Model

Owns normalized Freeciv facts consumed by the government, LLM agents, and tensor
executors.

Current implementation files:

- `../foreign_relations.py`: relation state, stance, threat, and diplomacy grounding.
- `../state_summary.py`: legal-action and entity-count helpers.
- `knowledge/freeciv_manual.py`: role-scoped Freeciv mechanic cards.
- `strategy/environment_explainer.py`: phase, pressures, risks, and opportunities.

Domain-model code may summarize game state, but it must not choose env actions.
Action ownership remains with roles and tensor executors.
