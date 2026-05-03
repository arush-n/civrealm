"""Decision contracts shared by LLM, tensor, and heuristic roles."""
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Tuple

from civrealm.civ_team.arbiter import Proposal


class DecisionSource:
    """Stable source labels for proposal metadata."""

    LLM = "llm"
    TENSOR_POLICY = "tensor_policy"
    HEURISTIC = "heuristic"
    UTILITY = "utility"


@dataclass
class ActionDecision:
    """Validated role-local choice before it becomes an env proposal."""

    action_name: Optional[str]
    score: float = 0.0
    source: str = DecisionSource.HEURISTIC
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


def coerce_decision(output: Any,
                    legal: Iterable[str],
                    source: str,
                    default_score: float = 0.0,
                    reason: str = "",
                    metadata: Optional[Dict[str, Any]] = None) -> ActionDecision:
    """Normalize LLM/policy outputs into a validated ``ActionDecision``.

    Accepted outputs are ``ActionDecision``, an action string, or
    ``(action_name, score)``. Invalid or missing actions become a decision with
    ``action_name=None`` so callers can cleanly fall back.
    """
    legal_names = set(legal or [])
    base_metadata = dict(metadata or {})

    if isinstance(output, ActionDecision):
        decision = output
        merged_metadata = dict(base_metadata)
        merged_metadata.update(decision.metadata)
        return _validated(
            action_name=decision.action_name,
            score=decision.score,
            source=decision.source or source,
            reason=decision.reason or reason,
            metadata=merged_metadata,
            legal_names=legal_names,
        )

    action_name = None
    score = default_score
    if isinstance(output, tuple):
        action_name, score = _tuple_action_score(output, default_score)
    elif isinstance(output, str):
        action_name = output
    elif output is None:
        action_name = None
    else:
        return ActionDecision(
            action_name=None,
            score=0.0,
            source=source,
            reason=f"unsupported decision output {type(output).__name__}",
            metadata=base_metadata,
        )

    return _validated(
        action_name=action_name,
        score=score,
        source=source,
        reason=reason,
        metadata=base_metadata,
        legal_names=legal_names,
    )


def proposal_from_decision(role_name: str,
                           ctrl_type: str,
                           actor_id: Any,
                           decision: Optional[ActionDecision],
                           urgency: float = 0.0,
                           reason: str = "") -> Optional[Proposal]:
    """Convert a validated role decision into the single env-action proposal."""
    if decision is None or decision.action_name is None:
        return None
    extra = dict(decision.metadata)
    extra.setdefault("source", decision.source)
    return Proposal(
        role_name=role_name,
        ctrl_type=ctrl_type,
        actor_id=actor_id,
        action_name=decision.action_name,
        score=decision.score,
        urgency=urgency,
        reason=decision.reason or reason,
        extra=extra,
    )


def env_action_tuple(proposal: Proposal) -> Tuple[str, Any, str]:
    """Return the exact tuple shape consumed by ``env.step``."""
    return proposal.ctrl_type, proposal.actor_id, proposal.action_name


def _validated(action_name: Optional[str],
               score: Any,
               source: str,
               reason: str,
               metadata: Dict[str, Any],
               legal_names: set) -> ActionDecision:
    if action_name not in legal_names:
        invalid_reason = reason or f"invalid action {action_name!r}"
        return ActionDecision(
            action_name=None,
            score=0.0,
            source=source,
            reason=invalid_reason,
            metadata=metadata,
        )
    return ActionDecision(
        action_name=action_name,
        score=_clamp_score(score),
        source=source,
        reason=reason,
        metadata=metadata,
    )


def _tuple_action_score(output: tuple, default_score: float) -> Tuple[Any, Any]:
    if not output:
        return None, default_score
    if len(output) == 1:
        return output[0], default_score
    return output[0], output[1]


def _clamp_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = 0.0
    return max(0.0, min(1.0, score))
