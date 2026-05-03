# Advisor Roles

Owns non-acting specialist subagents.

Current implementation file:

- `../advisors.py`: threat, settlement, city plan, mechanics, public mood,
  ambition, succession, strategy tutor, defense, diplomacy review, research,
  economy, and interaction-budget advisors.

Advisors write reports, memory, and latent requests. They never emit env-facing
actions. If an advisor starts needing a control surface, it should become an
executor role with an ownership contract.
