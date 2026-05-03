"""Shared setup helpers for local LLM adapters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from civrealm.civ_team.llm.budget import (
    LLMCallBudget,
    LLMBudgetConfig,
    swarm_model_for_agent,
)
from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig
from civrealm.civ_team.llm.resource_profile import (
    low_vram_testing_enabled,
    test_ollama_config,
)


@dataclass(frozen=True)
class LLMAdapterRuntime:
    client: OllamaClient
    budget: LLMCallBudget
    budget_config: LLMBudgetConfig


def build_adapter_runtime(role: str,
                          *,
                          client: Optional[OllamaClient] = None,
                          config: Optional[OllamaConfig] = None,
                          budget: Optional[LLMCallBudget] = None,
                          budget_config: Optional[LLMBudgetConfig] = None,
                          temperature: float = 0.1,
                          num_ctx: int = 2048,
                          timeout: float = 20.0) -> LLMAdapterRuntime:
    cfg = budget_config or (budget.config if budget is not None else LLMBudgetConfig())
    llm_budget = budget or LLMCallBudget(cfg)
    if config is not None:
        resolved_config = config
    elif low_vram_testing_enabled():
        resolved_config = test_ollama_config(temperature=temperature)
    else:
        resolved_config = OllamaConfig(
            model=swarm_model_for_agent(role, cfg),
            temperature=temperature,
            num_ctx=num_ctx,
            timeout=timeout,
        )
    return LLMAdapterRuntime(
        client=client or OllamaClient(resolved_config),
        budget=llm_budget,
        budget_config=cfg,
    )
