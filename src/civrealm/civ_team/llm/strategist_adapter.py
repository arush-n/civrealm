"""Ollama Strategist: turns game state into a GoalVector."""
from __future__ import annotations

from typing import Any, Dict, Optional

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig
from civrealm.civ_team.state_summary import count_entities


SYSTEM_PROMPT = (
    "You are the Strategist for a civilization in Freeciv. "
    "You set high-level priorities; tactical roles handle moves. "
    "Always respond with a single JSON object matching this schema:\n"
    "{\n"
    '  "expansion": number in [0,1],\n'
    '  "military": number in [0,1],\n'
    '  "tech": number in [0,1],\n'
    '  "diplomacy": number in [0,1],\n'
    '  "primary_rival": integer or null,\n'
    '  "tech_focus": [string, ...],\n'
    '  "build_focus": [string, ...],\n'
    '  "notes": string (<=200 chars)\n'
    "}\n"
    "The four weights should roughly sum to 1."
)


class OllamaStrategist:
    def __init__(self, client: Optional[OllamaClient] = None,
                 config: Optional[OllamaConfig] = None):
        self.client = client or OllamaClient(config)

    def plan(self, ctx) -> GoalVector:
        info = ctx.info or {}
        turn = info.get("turn", 0)
        n_cities = count_entities(info, ctx.observation, "city")
        n_units = count_entities(info, ctx.observation, "unit")
        n_enemy_units = count_entities(info, ctx.observation, "others_unit")
        n_enemy_cities = count_entities(info, ctx.observation, "others_city")
        recent = "\n".join(f"- {e}" for e in ctx.blackboard.recent_events[-8:]) or "(none)"

        user = (
            f"Turn {turn}. State summary:\n"
            f"- own cities: {n_cities}\n"
            f"- own units: {n_units}\n"
            f"- visible enemy units: {n_enemy_units}\n"
            f"- visible enemy cities: {n_enemy_cities}\n"
            f"Recent events:\n{recent}\n\n"
            "Return the JSON GoalVector now."
        )

        data = self.client.chat_json([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ])
        return _dict_to_goal(data)


def _clip01(x: Any, default: float = 0.25) -> float:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, f))


def _as_str_list(v: Any) -> list:
    if isinstance(v, list):
        return [str(x) for x in v if x]
    return []


def _dict_to_goal(d: Dict[str, Any]) -> GoalVector:
    if not isinstance(d, dict):
        return GoalVector()
    g = GoalVector(
        expansion_weight=_clip01(d.get("expansion"), 0.25),
        military_weight=_clip01(d.get("military"), 0.25),
        tech_weight=_clip01(d.get("tech"), 0.25),
        diplomacy_weight=_clip01(d.get("diplomacy"), 0.25),
        primary_rival_player_id=(int(d["primary_rival"])
                                  if isinstance(d.get("primary_rival"), (int, float))
                                  else None),
        tech_focus=_as_str_list(d.get("tech_focus")),
        build_focus=_as_str_list(d.get("build_focus")),
        notes=str(d.get("notes", ""))[:200],
    )
    return g
