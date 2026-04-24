"""Ollama Science Advisor: ranks tech_focus given the current situation."""
from __future__ import annotations

from typing import List, Optional

from civrealm.civ_team.llm.cache import LRUCache
from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig


SYSTEM_PROMPT = (
    "You are the Science Advisor in Freeciv. "
    "Given legal tech choices, pick ONE to research next. "
    'Respond as JSON: {"tech": "<exact legal name>", "reason": "<short>"}'
)


class OllamaScienceAdvisor:
    def __init__(self, client: Optional[OllamaClient] = None,
                 config: Optional[OllamaConfig] = None,
                 cache_size: int = 128):
        self.client = client or OllamaClient(config)
        self.cache = LRUCache(capacity=cache_size)

    def choose_tech(self, ctx, legal: List[str]) -> Optional[str]:
        goals = ctx.blackboard.goals
        key = (tuple(goals.tech_focus[:4]), tuple(sorted(legal)))
        hit = self.cache.get(key)
        if hit is not None:
            return hit if hit in legal else None
        user = (
            f"Strategist weights: expansion={goals.expansion_weight:.2f} "
            f"military={goals.military_weight:.2f} tech={goals.tech_weight:.2f} "
            f"diplomacy={goals.diplomacy_weight:.2f}\n"
            f"Strategist tech_focus (preferred order): {goals.tech_focus}\n"
            f"Legal: {legal}\n"
            "Pick one. Return JSON {tech, reason}."
        )
        data = self.client.chat_json([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ])
        pick = str((data or {}).get("tech", "")).strip()
        if pick in legal:
            self.cache.put(key, pick)
            return pick
        return None
