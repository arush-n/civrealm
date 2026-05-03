"""Low-compute LLM budgets and model-routing hints for CivTeam.

This module intentionally stays framework-free. The game loop already has
strong typed boundaries; the missing piece is a small policy that decides when
an LLM call is worth the latency and prompt cost.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _default_role_cooldowns() -> Dict[str, int]:
    return {
        "strategist": 5,
        "critic": 3,
        "diplomat": 1,
        "science": 2,
    }


@dataclass
class LLMBudgetConfig:
    """Runtime defaults for local, low-powered LLM use.

    The defaults favor qwen3.5:2b for strategic reasoning and qwen3.5:0.8b for
    narrow event-driven choices. The names can be overridden independently so
    experiments do not have to rewrite adapter code.
    """

    enabled: bool = True
    max_calls_per_turn: int = 1
    max_calls_per_role_per_turn: int = 1
    min_turns_between_calls: Dict[str, int] = field(
        default_factory=_default_role_cooldowns
    )
    max_legal_actions_for_llm: int = 24
    max_recent_events: int = 6
    max_proposals_for_critic: int = 8
    force_every_step: bool = field(default_factory=lambda: _env_bool(
        "CIVTEAM_LLM_EVERY_STEP", False))
    tiny_model: str = field(default_factory=lambda: os.getenv(
        "CIVTEAM_OLLAMA_TINY_MODEL", "qwen3.5:0.8b"))
    swarm_model: str = field(default_factory=lambda: os.getenv(
        "CIVTEAM_OLLAMA_SWARM_MODEL", "qwen3.5:0.8b"))
    small_model: str = field(default_factory=lambda: os.getenv(
        "CIVTEAM_OLLAMA_MODEL", "qwen3.5:2b"))
    larger_model: str = field(default_factory=lambda: os.getenv(
        "CIVTEAM_OLLAMA_LARGE_MODEL", "qwen3.5:4b"))


class LLMCallSkipped(RuntimeError):
    """Raised when a budget rule intentionally avoids an LLM call."""

    def __init__(self, role: str, reason: str):
        self.role = role
        self.reason = reason
        super().__init__(f"{role} LLM skipped: {reason}")


def every_step_budget_config(max_calls_per_step: int = 32) -> LLMBudgetConfig:
    """Return an opt-in config for dense LLM interaction tests.

    This disables role cooldowns and adapter cache reuse while keeping prompt
    limits bounded. It is intentionally not the live default because it is slow.
    """
    return LLMBudgetConfig(
        max_calls_per_turn=max(1, int(max_calls_per_step)),
        max_calls_per_role_per_turn=max(1, int(max_calls_per_step)),
        min_turns_between_calls={},
        max_legal_actions_for_llm=64,
        force_every_step=True,
    )


class LLMCallBudget:
    """Small turn-local budget that can be shared across role adapters."""

    def __init__(self, config: Optional[LLMBudgetConfig] = None):
        self.config = config or LLMBudgetConfig()
        self._turn_counts: Dict[int, int] = {}
        self._role_turn_counts: Dict[Tuple[int, str], int] = {}
        self._last_call_turn: Dict[str, int] = {}

    def block_reason(self, role: str, turn: int) -> Optional[str]:
        if not self.config.enabled:
            return None
        role_key = _role_key(role)
        turn_i = _safe_turn(turn)
        if self._turn_counts.get(turn_i, 0) >= self.config.max_calls_per_turn:
            return "turn_budget"
        if (
            self._role_turn_counts.get((turn_i, role_key), 0)
            >= self.config.max_calls_per_role_per_turn
        ):
            return "role_turn_budget"
        cooldown = self.config.min_turns_between_calls.get(role_key, 0)
        last = self._last_call_turn.get(role_key)
        if last is not None and cooldown > 0 and turn_i - last < cooldown:
            return "role_cooldown"
        return None

    def allow(self, role: str, turn: int) -> bool:
        return self.block_reason(role, turn) is None

    def record(self, role: str, turn: int) -> None:
        role_key = _role_key(role)
        turn_i = _safe_turn(turn)
        self._turn_counts[turn_i] = self._turn_counts.get(turn_i, 0) + 1
        key = (turn_i, role_key)
        self._role_turn_counts[key] = self._role_turn_counts.get(key, 0) + 1
        self._last_call_turn[role_key] = turn_i

    def try_acquire(self, role: str, turn: int) -> Tuple[bool, str]:
        reason = self.block_reason(role, turn)
        if reason is not None:
            return False, reason
        self.record(role, turn)
        return True, "allowed"


def turn_from_context(ctx: Any) -> int:
    info = getattr(ctx, "info", {}) or {}
    blackboard = getattr(ctx, "blackboard", None)
    return _safe_turn(info.get("turn", getattr(blackboard, "turn", 0)))


def legal_set_too_large(legal: Sequence[str],
                        config: Optional[LLMBudgetConfig] = None) -> bool:
    cfg = config or LLMBudgetConfig()
    return len(legal or []) > cfg.max_legal_actions_for_llm


def select_model_for_task(task: str, *,
                          legal_count: int = 0,
                          proposal_count: int = 0,
                          urgency: float = 0.0,
                          swarm_agent: bool = False,
                          config: Optional[LLMBudgetConfig] = None) -> str:
    """Return the cheapest default model that should be competent enough.

    This is a routing hint rather than a hard adapter switch. Current adapters
    still honor their OllamaConfig, but tests and orchestration can use this to
    keep role-specific experiments consistent.
    """
    cfg = config or LLMBudgetConfig()
    role = _role_key(task)
    if swarm_agent and role in {"strategist", "diplomat", "science"}:
        return cfg.swarm_model
    if role in {"diplomat", "science"} and legal_count <= 8:
        return cfg.tiny_model
    if role == "critic" and proposal_count <= 4:
        return cfg.tiny_model
    if urgency >= 0.95:
        return cfg.larger_model
    return cfg.small_model


def swarm_model_for_agent(role: str,
                          config: Optional[LLMBudgetConfig] = None) -> str:
    return select_model_for_task(
        role,
        swarm_agent=True,
        config=config,
    )


def mark_skip(ctx: Any, role: str, reason: str) -> None:
    blackboard = getattr(ctx, "blackboard", None)
    if blackboard is None:
        return
    blackboard.bump("llm.skipped")
    blackboard.bump(f"llm.skipped.{reason}")
    blackboard.bump(f"llm.skipped.{_role_key(role)}.{reason}")


def mark_call(ctx: Any, role: str) -> None:
    blackboard = getattr(ctx, "blackboard", None)
    if blackboard is not None:
        blackboard.bump("llm.call")
        blackboard.bump(f"llm.call.{_role_key(role)}")


def _role_key(role: str) -> str:
    return str(role or "unknown").lower().strip()


def _safe_turn(turn: Any) -> int:
    try:
        return int(turn)
    except (TypeError, ValueError):
        return 0
