"""Small helper functions for the Ollama strategist adapter."""
from __future__ import annotations

import json

from civrealm.civ_team.llm.few_shot_bank import FewShotBank


def few_shot_prefix(bank: FewShotBank, ctx, n_cities: int, n_enemy_units: int,
                    max_chars: int | None = None) -> str:
    if not bank.examples:
        return ""
    bb = getattr(ctx, "blackboard", None)
    plan = getattr(bb, "opening_plan", None) if bb is not None else None
    state = plan.get("state") if isinstance(plan, dict) else None
    phase = state.get("phase") if isinstance(state, dict) else "bootstrap"
    examples = bank.exemplars_for(
        phase=phase,
        contact=bool(n_enemy_units > 0),
        cities=n_cities,
    )
    text = bank.render(examples)
    if max_chars is None or len(text) <= max_chars:
        return text
    if not examples:
        return ""
    ex = examples[0]
    goal = dict(ex.goal)
    if "notes" in goal:
        goal["notes"] = str(goal["notes"])[:60]
    compact = (
        "Past plan example: "
        f"phase={ex.phase} contact={ex.contact} cities~{ex.cities_bucket} "
        f"outcome={ex.outcome}; goal={json.dumps(goal, sort_keys=True)}"
    )
    return compact[:max_chars]


def phase_temperature(ctx) -> float:
    bb = getattr(ctx, "blackboard", None)
    plan = getattr(bb, "opening_plan", None) if bb is not None else None
    state = plan.get("state") if isinstance(plan, dict) else None
    phase = state.get("phase") if isinstance(state, dict) else None
    if phase in {"bootstrap", "expansion"}:
        return 0.5
    if phase == "defensive_contact":
        return 0.1
    return 0.2
