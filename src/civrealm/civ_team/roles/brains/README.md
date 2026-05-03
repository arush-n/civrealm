# Brain Roles

Owns high-level LLM-facing roles.

Current implementation files:

- `../strategist.py`: goal vectors, opening/contextualization, and council routing.
- `../diplomat.py`: exact legal diplomacy/player proposals.
- `../science.py`: exact legal technology proposals.

Brain roles can call tools/subagents and produce goals or legal proposals on
their owned surfaces. They should not own tensor execution surfaces.
