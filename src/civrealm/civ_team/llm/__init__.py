"""LLM adapters, budgets, tools, and swarm-style orchestration for CivTeam."""

from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig
from civrealm.civ_team.llm.resource_profile import (
    LLMRuntimeProfile,
    three_gb_quantized_test_profile,
    test_ollama_config,
)
from civrealm.civ_team.llm.strategist_adapter import OllamaStrategist
from civrealm.civ_team.llm.diplomat_adapter import OllamaDiplomat
from civrealm.civ_team.llm.science_adapter import OllamaScienceAdvisor
from civrealm.civ_team.llm.cache import LRUCache, state_signature, memoize
from civrealm.civ_team.llm.async_strategist import AsyncStrategist
from civrealm.civ_team.llm.critic import OllamaCritic
from civrealm.civ_team.llm.memory_reflector import (
    DeterministicEpisodeMemoryProcessor,
    LLMEpisodeMemoryProcessor,
    MemoryPersona,
    get_persona,
)
from civrealm.civ_team.llm.swarm_runtime import (
    SWARM_AGENT_SPECS,
    SwarmAgentSpec,
    build_swarm_context,
)
from civrealm.civ_team.llm.budget import (
    LLMCallBudget,
    LLMBudgetConfig,
    LLMCallSkipped,
    every_step_budget_config,
    select_model_for_task,
    swarm_model_for_agent,
)
from civrealm.civ_team.llm.runtime import LLMAdapterRuntime, build_adapter_runtime

__all__ = [
    "OllamaClient", "OllamaConfig",
    "LLMRuntimeProfile", "three_gb_quantized_test_profile", "test_ollama_config",
    "OllamaStrategist", "OllamaDiplomat", "OllamaScienceAdvisor",
    "LRUCache", "state_signature", "memoize",
    "AsyncStrategist", "OllamaCritic",
    "LLMCallBudget", "LLMBudgetConfig", "LLMCallSkipped",
    "every_step_budget_config",
    "select_model_for_task", "swarm_model_for_agent",
    "LLMAdapterRuntime", "build_adapter_runtime",
    "SWARM_AGENT_SPECS", "SwarmAgentSpec", "build_swarm_context",
    "MemoryPersona", "get_persona",
    "LLMEpisodeMemoryProcessor", "DeterministicEpisodeMemoryProcessor",
]
