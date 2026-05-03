# Runtime Roles

Roles are the acting and advising modules used by `CivTeam`.

- LLM-facing roles: `strategist`, `diplomat`, `science`.
- Tensor/heuristic executor roles: `military`, `engineer`, `governor`, `economy`.
- Advisor subagents: `advisors.py`.
- Safety fallback: `utility`.

Role files should stay focused on proposing actions or producing advisor
reports. Cross-role theory and contracts belong in `civ_team/architecture/`.
