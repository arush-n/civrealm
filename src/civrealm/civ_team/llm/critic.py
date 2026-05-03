"""LLM critic: reviews a batch of role proposals and returns vetos / boosts.

Used by the arbiter as an optional final filter on tight calls. Keep its
budget small — one call per step would ruin throughput. Typical pattern:
  if arbiter priority gap < threshold: consult critic.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.llm.budget import (
    LLMCallBudget,
    LLMBudgetConfig,
)
from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig


SYSTEM_PROMPT = (
    "You are a Tactical Reviewer for a civilization in Freeciv. "
    "Given a short list of candidate actions proposed by different role "
    "agents, return a JSON list of per-role score adjustments in [-0.5, 0.5]. "
    "Example output: {\"military\": 0.3, \"governor\": -0.2}. "
    "Only name roles from the provided list."
)


class OllamaCritic:
    def __init__(self, client: Optional[OllamaClient] = None,
                 config: Optional[OllamaConfig] = None,
                 budget: Optional[LLMCallBudget] = None,
                 budget_config: Optional[LLMBudgetConfig] = None):
        self.client = client or OllamaClient(config)
        self.budget_config = budget_config or (
            budget.config if budget is not None else LLMBudgetConfig()
        )
        self.budget = budget or LLMCallBudget(self.budget_config)

    def adjust(self, proposals: List[Proposal],
               context_summary: str = "") -> Dict[str, float]:
        if not proposals:
            return {}
        if len(proposals) > self.budget_config.max_proposals_for_critic:
            return {}
        lines = [
            f"- {p.role_name}: {p.ctrl_type}:{p.actor_id} -> {p.action_name} "
            f"(score={p.score:.2f}, urgency={p.urgency:.2f}, reason={p.reason})"
            for p in proposals
        ]
        user = (
            f"{context_summary}\n\nProposals:\n" + "\n".join(lines) +
            "\n\nReturn JSON like {\"role_name\": adjustment_in_[-0.5,0.5], ...}."
        )
        data = self.client.chat_json([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ])
        out: Dict[str, float] = {}
        if isinstance(data, dict):
            for k, v in data.items():
                try:
                    out[str(k)] = max(-0.5, min(0.5, float(v)))
                except (TypeError, ValueError):
                    continue
        return out
