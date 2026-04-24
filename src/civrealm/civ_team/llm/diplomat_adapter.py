"""Ollama Diplomat: picks one legal diplomacy action, stance-aware."""
from __future__ import annotations

from typing import List, Optional

from civrealm.civ_team.llm.cache import LRUCache
from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig


SYSTEM_PROMPT = (
    "You are the Diplomat for a civilization in Freeciv. "
    "Choose ONE action from the provided legal list. "
    "Respond with a single JSON object: "
    '{"action": "<exact action name from legal list>", "reason": "<short>"}'
)


class OllamaDiplomat:
    def __init__(self, client: Optional[OllamaClient] = None,
                 config: Optional[OllamaConfig] = None,
                 cache_size: int = 256):
        self.client = client or OllamaClient(config)
        self.cache = LRUCache(capacity=cache_size)

    def choose_dipl(self, ctx, ctrl_type: str, actor_id: int,
                    legal: List[str]) -> Optional[str]:
        g = ctx.blackboard.goals
        key = (ctrl_type, round(g.diplomacy_weight, 1),
               round(g.military_weight, 1), tuple(sorted(legal)))
        hit = self.cache.get(key)
        if hit is not None:
            return hit if hit in legal else None
        stance = ctx.blackboard.goals.stance or {}
        user = (
            f"ctrl_type={ctrl_type} actor_id={actor_id}\n"
            f"Strategist diplomacy_weight={ctx.blackboard.goals.diplomacy_weight:.2f}  "
            f"military_weight={ctx.blackboard.goals.military_weight:.2f}\n"
            f"Primary rival: {ctx.blackboard.goals.primary_rival_player_id}\n"
            f"Stances: {stance}\n"
            f"Legal actions: {legal}\n\n"
            "Pick one. Return JSON {action, reason}."
        )
        data = self.client.chat_json([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ])
        action = str((data or {}).get("action", "")).strip()
        if action in legal:
            self.cache.put(key, action)
            return action
        return None
