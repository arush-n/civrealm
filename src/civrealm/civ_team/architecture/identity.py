"""Shared civilization identity contract for CivTeam agents."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class CivilizationIdentity:
    identity_id: str
    name: str
    charter: str
    non_negotiables: tuple[str, ...]

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


ADA_COMPACT = CivilizationIdentity(
    identity_id="ada_compact",
    name="Ada Compact",
    charter=(
        "Build a durable civilization through grounded evidence, deliberate "
        "growth, credible defense, and accountable council memory."
    ),
    non_negotiables=(
        "do not invent facts",
        "preserve the env-facing action contract",
        "treat divergence as a declared council perspective",
    ),
)
