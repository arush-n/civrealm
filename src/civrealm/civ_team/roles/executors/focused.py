"""Focused tensor-agent identities under broad CivTeam executor roles.

The public role names stay stable for checkpoint compatibility, but each
env-facing executor decision is annotated with a narrower responsibility. This
makes traces, metrics, and later retraining show which low-level agent needs
work without changing the Freeciv action tuple.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence


@dataclass(frozen=True)
class FocusedTensorAgent:
    name: str
    parent_role: str
    jurisdiction: str
    directive: str
    tags: tuple[str, ...]

    def metadata(self) -> Dict[str, Any]:
        return {
            "tensor_agent": self.name,
            "tensor_parent_role": self.parent_role,
            "tensor_jurisdiction": self.jurisdiction,
            "tensor_directive": self.directive,
            "tensor_tags": list(self.tags),
        }


SETTLEMENT_EXECUTOR = FocusedTensorAgent(
    "settlement_executor",
    "engineer",
    "settlers and city founding",
    "convert expansion orders into legal settler movement or city founding",
    ("expansion", "settlement", "settler"),
)
WORKER_INFRASTRUCTURE_EXECUTOR = FocusedTensorAgent(
    "worker_infrastructure_executor",
    "engineer",
    "workers, roads, mines, irrigation",
    "improve and connect territory without stealing settler duties",
    ("infrastructure", "worker", "development"),
)
RECON_EXECUTOR = FocusedTensorAgent(
    "recon_executor",
    "engineer",
    "scouts, explorers, caravans",
    "reveal useful map information and route safely",
    ("exploration", "recon", "map"),
)
FIELD_DEFENSE_EXECUTOR = FocusedTensorAgent(
    "field_defense_executor",
    "military",
    "combat units and city screens",
    "protect cities, screen settlers, and attack only when justified",
    ("defense", "military", "threat"),
)
CITY_GROWTH_EXECUTOR = FocusedTensorAgent(
    "city_growth_executor",
    "governor",
    "settlers, workers, food growth",
    "turn city production orders into growth and expansion outputs",
    ("city", "growth", "expansion"),
)
CITY_DEFENSE_EXECUTOR = FocusedTensorAgent(
    "city_defense_executor",
    "governor",
    "defensive unit and building production",
    "convert threat pressure into defenders, barracks, or walls",
    ("city", "defense", "military"),
)
CITY_ECONOMY_EXECUTOR = FocusedTensorAgent(
    "city_economy_executor",
    "governor",
    "science, markets, and economic buildings",
    "compound research and gold once growth pressure is handled",
    ("city", "economy", "science"),
)
CITY_MICRO_EXECUTOR = FocusedTensorAgent(
    "city_micro_executor",
    "governor",
    "city worker tiles and citizen assignment",
    "adjust city-local tile work only when a trained checkpoint exposes the micro surface",
    ("city", "micro", "growth"),
)


def classify_engineer_tensor_agent(unit_name: str,
                                   legal: Sequence[str]) -> FocusedTensorAgent:
    text = _normalize(unit_name)
    legal_text = _normalize(" ".join(legal))
    if "settler" in text or "build city" in legal_text:
        return SETTLEMENT_EXECUTOR
    if any(k in text for k in ("worker", "engineer")):
        return WORKER_INFRASTRUCTURE_EXECUTOR
    if any(k in text for k in ("explorer", "scout", "caravan")):
        return RECON_EXECUTOR
    return RECON_EXECUTOR if "move" in legal_text else WORKER_INFRASTRUCTURE_EXECUTOR


def classify_military_tensor_agent(_unit_name: str,
                                   _legal: Sequence[str]) -> FocusedTensorAgent:
    return FIELD_DEFENSE_EXECUTOR


def classify_governor_tensor_agent(legal: Sequence[str],
                                   focus: Sequence[str],
                                   goal: Dict[str, Any]) -> FocusedTensorAgent:
    action_text = _normalize(" ".join(legal))
    if action_text:
        if (
            "city work " in action_text
            or "city unwork " in action_text
            or "city change specialist " in action_text
        ):
            return CITY_MICRO_EXECUTOR
        if any(k in action_text for k in ("settlers", "workers", "granary", "aqueduct")):
            return CITY_GROWTH_EXECUTOR
        if any(k in action_text for k in ("warrior", "barracks", "walls", "phalanx")):
            return CITY_DEFENSE_EXECUTOR
        if any(k in action_text for k in ("library", "marketplace", "coinage", "bank", "university")):
            return CITY_ECONOMY_EXECUTOR

    text = _normalize(" ".join(focus))
    military_weight = _float(goal.get("military", goal.get("military_weight", 0.0)))
    if military_weight >= 0.35 or any(k in text for k in ("warrior", "barracks", "walls", "phalanx")):
        return CITY_DEFENSE_EXECUTOR
    if any(k in text for k in ("settlers", "workers", "granary", "aqueduct")):
        return CITY_GROWTH_EXECUTOR
    return CITY_ECONOMY_EXECUTOR


def _normalize(value: Any) -> str:
    return str(value or "").lower().replace("_", " ").replace("-", " ")


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
