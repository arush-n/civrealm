"""Prompt templates for the Freeciv strategist adapter."""
from __future__ import annotations

import os
from typing import Any

from civrealm.civ_team.llm.schemas import GoalVectorResponse, schema_text


SYSTEM_PROMPT = (
    "You are the Strategist for a civilization in Freeciv. "
    "You set high-level priorities; tactical roles handle moves. "
    "Use the decision_context tool to decide which advisors matter and which "
    "tensor executor roles should receive pressure this turn. "
    "Think in concrete Freeciv terms: city count, settler surfaces, worker "
    "improvements, city food/unrest/disease pressure, rival threat, and bounded "
    "rollout forecasts. Avoid generic empire prose unless it changes those "
    "gameplay variables. "
    "Always respond with a single JSON object matching this schema:\n"
    "{\n"
    '  "expansion": number in [0,1],\n'
    '  "military": number in [0,1],\n'
    '  "tech": number in [0,1],\n'
    '  "diplomacy": number in [0,1],\n'
    '  "primary_rival": integer or null,\n'
    '  "stance": {"<player_id>": "cooperative|neutral|wary|hostile"},\n'
    '  "tech_focus": [string, ...],\n'
    '  "build_focus": [string, ...],\n'
    '  "notes": string (<=200 chars)\n'
    "}\n"
    "The four weights should roughly sum to 1. Ground diplomacy in visible "
    "Freeciv state, repeated-game reciprocity, deterrence, and legal treaty "
    "affordances; do not invent civilizations that are not listed. Never return "
    "all-zero weights. If no foreign civilization is listed, primary_rival must "
    "be null and stance must be {}. tech_focus must contain Freeciv technologies "
    "such as Pottery, Bronze Working, The Wheel, Currency; build_focus must "
    "contain Freeciv units/buildings such as Settlers, Workers, Warriors, Granary. "
    "Do not put advisor, department, or executor names in tech_focus/build_focus.\n"
    f"Pydantic JSON schema: {schema_text(GoalVectorResponse)}"
)

TINY_SYSTEM_PROMPT = (
    "You are the Freeciv strategist. Return only one valid JSON object with "
    "keys expansion, military, tech, diplomacy, primary_rival, stance, "
    "tech_focus, build_focus, notes. Weights must be numbers in [0,1] and "
    "roughly sum to 1. Use concrete Freeciv facts only."
)


def tiny_user_prompt(turn: Any,
                     n_cities: int,
                     n_units: int,
                     n_enemy_units: int,
                     n_enemy_cities: int,
                     relations: str,
                     recent: str,
                     ctx: Any) -> str:
    goal = ctx.blackboard.goals.as_dict()
    return (
        f"Turn={turn}; own_cities={n_cities}; own_units={n_units}; "
        f"visible_enemy_units={n_enemy_units}; visible_enemy_cities={n_enemy_cities}.\n"
        f"Foreign civilizations: {relations or '(none)'}\n"
        f"Recent events: {recent}\n"
        f"Current weights: expansion={goal.get('expansion', 0.25)}, "
        f"military={goal.get('military', 0.25)}, tech={goal.get('tech', 0.25)}, "
        f"diplomacy={goal.get('diplomacy', 0.25)}.\n"
        "Freeciv grounding: below 3 cities with no visible threat usually needs "
        "Settlers, Workers, Granary, and Pottery/The Wheel/Currency. Visible "
        "enemy pressure should raise military and Bronze Working/Warriors. "
        "No contact means primary_rival=null and neutral stances.\n"
        "Return JSON only."
    )


def tiny_strategist_prompt_enabled(client: Any) -> bool:
    raw = os.getenv("CIVTEAM_TINY_STRATEGIST_PROMPT")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    model = str(getattr(getattr(client, "cfg", None), "model", "") or "").lower()
    return "0.8b" in model or "0_8b" in model
