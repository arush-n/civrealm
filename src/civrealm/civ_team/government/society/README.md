# Society Interface

Owns the government-facing interpretation of office holders, ambition, factions,
public mood, and succession.

Current implementation files:

- `architecture/ecosystem.py`: office specs, holders, succession, and council voting.
- `architecture/persona.py`: bounded persona projection for prompts and traces.
- `roles/advisors.py`: `public_mood`, `ambition_broker`, `succession_council`,
  and `strategy_tutor` advisor outputs.

Society state may bias reports, council scores, and routing pressure. It may not
emit env actions or bypass source governance.
