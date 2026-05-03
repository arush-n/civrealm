"""Local repair for LLM legal-action choices."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence


Matcher = Callable[[str, Sequence[str]], str | None]


@dataclass(frozen=True)
class LocalActionRepair:
    action: str
    candidate: str
    source_field: str


def local_legal_action_repair(data: Any,
                              legal: Sequence[str],
                              *,
                              primary_field: str,
                              aliases: Sequence[str] = (),
                              matcher: Matcher | None = None) -> LocalActionRepair | None:
    """Map malformed or near-miss LLM JSON back onto an exact legal action."""
    candidates = _candidate_fields(data, primary_field, aliases)
    match_fn = matcher or _default_match
    for source_field, candidate in candidates:
        match = match_fn(candidate, legal)
        if match is not None:
            return LocalActionRepair(match, candidate, source_field)
    return None


def _candidate_fields(data: Any,
                      primary_field: str,
                      aliases: Sequence[str]) -> list[tuple[str, str]]:
    if isinstance(data, str):
        return [("raw", data)]
    if not isinstance(data, Mapping):
        return []
    fields = [primary_field, *aliases]
    out = []
    for field in fields:
        value = data.get(field)
        if value is not None:
            out.append((field, str(value)))
    return out


def _default_match(candidate: str, legal: Sequence[str]) -> str | None:
    if candidate in legal:
        return candidate
    normalized = {_norm(action): action for action in legal}
    return normalized.get(_norm(candidate))


def _norm(text: str) -> str:
    return " ".join(str(text or "").lower().replace("_", " ").split())
