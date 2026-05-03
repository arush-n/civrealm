"""Source-gating policy for LLM/tensor/heuristic action proposals.

Heuristics are useful teachers and safety fallbacks, but they should not hide
whether the model-backed hierarchy can run the civilization. This module gives
the orchestrator explicit modes for when handwritten actions may reach the
arbiter.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Set

MODEL_SOURCES = {"llm", "tensor_policy"}
FALLBACK_SOURCES = {"heuristic", "utility"}

COMPLEX_CTRL_TYPES = {"city", "tech", "gov", "dipl", "player"}
COMPLEX_ACTION_TERMS = (
    "build city", "produce", "buy production", "research", "tech goal",
    "government", "revolution", "attack", "bombard", "declare war",
    "add clause", "remove clause", "treaty", "peace",
)
SIMPLE_ACTION_TERMS = (
    "keep activity", "cancel order", "move", "irrigation", "mine",
    "build road", "plant", "cultivate", "fortify", "sentry",
)


@dataclass
class SourceGovernance:
    """Filter proposals before arbitration according to source policy.

    Modes:
    - ``bootstrap``: preserve legacy behavior; all legal sources may act.
    - ``prefer_model``: if a complex move is on the table, only LLM/tensor
      proposals may act. Heuristics are allowed on simple maintenance-only
      surfaces.
    - ``model_only``: only LLM/tensor proposals may act.
    """

    mode: str = "bootstrap"

    def filter(self,
               proposals: Sequence[Any],
               blackboard: Any,
               allowed_sources: Optional[Iterable[str]] = None) -> List[Any]:
        rows = list(proposals)
        if not rows:
            return []
        if allowed_sources is not None:
            return self._hard_filter(rows, blackboard, set(allowed_sources))
        if self.mode == "bootstrap":
            return rows
        if self.mode == "model_only":
            return self._hard_filter(rows, blackboard, MODEL_SOURCES)
        if self.mode != "prefer_model":
            raise ValueError(f"unknown source governance mode: {self.mode!r}")

        complex_present = any(action_complexity(p) == "complex" for p in rows)
        kept: List[Any] = []
        for proposal in rows:
            source = proposal_source(proposal)
            if source in MODEL_SOURCES:
                kept.append(proposal)
            elif source in FALLBACK_SOURCES and model_repair(proposal):
                kept.append(proposal)
                _bump(blackboard, f"proposal.fallback_allowed.{source}.model_repair")
            elif source in FALLBACK_SOURCES and not complex_present:
                kept.append(proposal)
                _bump(blackboard, f"proposal.fallback_allowed.{source}.simple_turn")
            else:
                reason = "complex_surface" if complex_present else "unsupported_source"
                _bump(blackboard, f"proposal.filtered_source.{source}.{reason}")
        if not kept:
            _log(blackboard, "source governance produced no env proposal")
        return kept

    def _hard_filter(self,
                     proposals: Sequence[Any],
                     blackboard: Any,
                     allowed_sources: Set[str]) -> List[Any]:
        kept = []
        for proposal in proposals:
            source = proposal_source(proposal)
            if source in allowed_sources:
                kept.append(proposal)
            else:
                _bump(blackboard, f"proposal.filtered_source.{source}")
        if proposals and not kept:
            allowed = ",".join(sorted(allowed_sources))
            _log(blackboard, f"all proposals filtered by allowed_action_sources={allowed}")
        return kept


def proposal_source(proposal: Any) -> str:
    return str((getattr(proposal, "extra", {}) or {}).get("source", "unknown"))


def model_repair(proposal: Any) -> bool:
    """Return whether a fallback proposal is an explicit model-failure repair."""

    extra = getattr(proposal, "extra", {}) or {}
    return bool(
        extra.get("model_repair")
        or extra.get("task_alignment_repair")
        or extra.get("repair_from_model_failure")
    )


def action_complexity(proposal: Any) -> str:
    ctrl = str(getattr(proposal, "ctrl_type", "") or "")
    action = _norm(getattr(proposal, "action_name", ""))
    if ctrl in COMPLEX_CTRL_TYPES:
        return "complex"
    if any(term in action for term in COMPLEX_ACTION_TERMS):
        return "complex"
    if any(term in action for term in SIMPLE_ACTION_TERMS):
        return "simple"
    return "complex"


def _bump(blackboard: Any, key: str) -> None:
    bump = getattr(blackboard, "bump", None)
    if callable(bump):
        bump(key)


def _log(blackboard: Any, message: str) -> None:
    log_event = getattr(blackboard, "log_event", None)
    if callable(log_event):
        log_event(message)


def _norm(value: Any) -> str:
    return str(value or "").lower().replace("_", " ")
