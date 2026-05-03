"""Mode-aware fallback policy audits for CivTeam traces.

Smoke validation proves selected actions are legal. This module asks a
different question: did a configured decision source actually own the decisions
it was supposed to own, or did the run quietly limp along on heuristics?
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from civrealm.civ_team.interaction import DecisionSource


@dataclass(frozen=True)
class ModeFallbackPolicy:
    """Expected decision ownership for one runtime mode."""

    require_llm_goal: bool = False
    forbid_heuristic_goal: bool = False
    tensor_roles: Sequence[str] = field(default_factory=tuple)
    llm_action_roles: Sequence[str] = field(default_factory=tuple)
    forbid_invalid_llm: bool = True
    forbid_invalid_tensor: bool = True


MODE_FALLBACK_POLICIES: Dict[str, ModeFallbackPolicy] = {
    "heuristic": ModeFallbackPolicy(
        require_llm_goal=False,
        forbid_heuristic_goal=False,
        tensor_roles=(),
        llm_action_roles=(),
    ),
    "nn_governor": ModeFallbackPolicy(
        tensor_roles=("governor",),
    ),
    "ollama_strategist": ModeFallbackPolicy(
        require_llm_goal=True,
        forbid_heuristic_goal=True,
    ),
    "ollama_full": ModeFallbackPolicy(
        require_llm_goal=True,
        forbid_heuristic_goal=True,
        llm_action_roles=("diplomat", "science"),
    ),
    "hybrid": ModeFallbackPolicy(
        require_llm_goal=True,
        forbid_heuristic_goal=True,
        tensor_roles=("engineer", "governor", "military"),
        llm_action_roles=("diplomat",),
    ),
    "bc_executor": ModeFallbackPolicy(
        require_llm_goal=True,
        forbid_heuristic_goal=True,
        tensor_roles=("engineer", "governor", "military"),
    ),
    "government_hybrid": ModeFallbackPolicy(
        require_llm_goal=True,
        forbid_heuristic_goal=True,
        tensor_roles=("engineer", "governor", "military"),
        llm_action_roles=("diplomat", "science"),
    ),
    "government_hybrid_ctde_probe": ModeFallbackPolicy(
        require_llm_goal=True,
        forbid_heuristic_goal=True,
        tensor_roles=("engineer", "governor"),
        llm_action_roles=("diplomat", "science"),
    ),
    "government_hybrid_untrained_tensor": ModeFallbackPolicy(
        require_llm_goal=True,
        forbid_heuristic_goal=True,
        tensor_roles=("engineer", "governor"),
        llm_action_roles=("diplomat", "science"),
    ),
    "trained": ModeFallbackPolicy(
        require_llm_goal=True,
        forbid_heuristic_goal=True,
        tensor_roles=("engineer", "governor", "military"),
    ),
}


def audit_fallback_policy(records: Iterable[Mapping[str, Any]],
                          mode: str) -> Dict[str, Any]:
    """Return whether fallback behavior matches the configured runtime mode."""
    all_records = list(records)
    actions = [r for r in all_records if r.get("type") == "action"]
    metrics = _summary_metrics(all_records)
    policy = _policy_for_mode(mode)
    errors: List[str] = []
    role_source_counts = _role_source_counts(actions)

    goal_llm = float(metrics.get("goal_source.llm", 0.0))
    goal_heuristic = float(metrics.get("goal_source.heuristic", 0.0))
    invalid_llm = _fallback_metric(metrics, "llm")
    invalid_tensor = _fallback_metric(metrics, "tensor")

    if policy.require_llm_goal and goal_llm <= 0.0:
        errors.append("expected an LLM GoalVector, observed none")
    if policy.forbid_heuristic_goal and goal_heuristic > 0.0:
        errors.append(
            f"heuristic goal fallback occurred {goal_heuristic:g} time(s)"
        )
    if policy.forbid_invalid_llm and invalid_llm > 0.0:
        errors.append(f"invalid LLM fallback occurred {invalid_llm:g} time(s)")
    if policy.forbid_invalid_tensor and invalid_tensor > 0.0:
        errors.append(
            f"invalid tensor fallback occurred {invalid_tensor:g} time(s)"
        )

    for role in policy.tensor_roles:
        counts = role_source_counts.get(role, {})
        total = sum(counts.values())
        if total <= 0:
            continue
        tensor_count = counts.get(DecisionSource.TENSOR_POLICY, 0)
        heuristic_count = counts.get(DecisionSource.HEURISTIC, 0)
        if tensor_count <= 0:
            errors.append(f"{role} acted but no tensor_policy action was selected")
        if heuristic_count > 0:
            errors.append(
                f"{role} selected heuristic action(s) despite tensor ownership"
            )

    for role in policy.llm_action_roles:
        counts = role_source_counts.get(role, {})
        total = sum(counts.values())
        if total <= 0:
            continue
        llm_count = counts.get(DecisionSource.LLM, 0)
        heuristic_count = counts.get(DecisionSource.HEURISTIC, 0)
        if llm_count <= 0:
            errors.append(f"{role} acted but no llm action was selected")
        if heuristic_count > 0:
            errors.append(
                f"{role} selected heuristic action(s) despite LLM ownership"
            )

    return {
        "ok": not errors,
        "mode": mode,
        "policy": {
            "require_llm_goal": policy.require_llm_goal,
            "forbid_heuristic_goal": policy.forbid_heuristic_goal,
            "tensor_roles": list(policy.tensor_roles),
            "llm_action_roles": list(policy.llm_action_roles),
            "forbid_invalid_llm": policy.forbid_invalid_llm,
            "forbid_invalid_tensor": policy.forbid_invalid_tensor,
        },
        "errors": errors,
        "metrics": {
            "goal_source.llm": goal_llm,
            "goal_source.heuristic": goal_heuristic,
            "fallback.invalid_llm": invalid_llm,
            "fallback.invalid_tensor": invalid_tensor,
        },
        "role_source_counts": role_source_counts,
    }


def _policy_for_mode(mode: str) -> ModeFallbackPolicy:
    normalized = "ollama_full" if mode == "ollama" else mode
    return MODE_FALLBACK_POLICIES.get(normalized, ModeFallbackPolicy())


def _role_source_counts(actions: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = {}
    for record in actions:
        role = str(record.get("role") or "unknown")
        source = str(record.get("source") or "unknown")
        counts.setdefault(role, {})
        counts[role][source] = counts[role].get(source, 0) + 1
    return counts


def _summary_metrics(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    summary: Mapping[str, Any] = {}
    for record in reversed(records):
        if record.get("type") == "summary":
            summary = record
            break
    snapshot = summary.get("snapshot") if isinstance(summary, Mapping) else {}
    metrics = snapshot.get("metrics") if isinstance(snapshot, Mapping) else {}
    return dict(metrics or {}) if isinstance(metrics, Mapping) else {}


def _fallback_metric(metrics: Mapping[str, Any], source: str) -> float:
    total = 0.0
    suffix = f"invalid_{source}"
    for key, value in metrics.items():
        key_text = str(key)
        if key_text == f"fallback.{suffix}" or key_text.startswith(f"fallback.{suffix}."):
            try:
                total += float(value)
            except (TypeError, ValueError):
                continue
    return total
