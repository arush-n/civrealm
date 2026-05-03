"""Stateful, namespaced memory for CivTeam agents.

The store is intentionally lightweight: it gives abstract LLM/government
agents a scoped retrieval surface without forcing every prompt to ingest the
whole blackboard or raw Freeciv state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple


@dataclass
class MemoryRecord:
    namespace: str
    key: str
    value: Any
    writer: str
    turn: int
    confidence: float = 1.0
    tags: Tuple[str, ...] = ()
    version: int = 1

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["tags"] = list(self.tags)
        return data


@dataclass
class MemoryWriteResult:
    ok: bool
    record: Optional[MemoryRecord] = None
    reason: str = ""


@dataclass(frozen=True)
class MemoryQuery:
    """Recipient-scoped memory request from an abstract agent."""

    recipient: str
    departments: Tuple[str, ...] = ()
    subdepartments: Tuple[str, ...] = ()
    purpose: str = ""
    tags: Tuple[str, ...] = ()
    limit: int = 6


@dataclass(frozen=True)
class MemoryCue:
    """Compact, scored record returned to an agent context window."""

    namespace: str
    key: str
    writer: str
    turn: int
    confidence: float
    tags: Tuple[str, ...]
    relevance: float
    matched_terms: Tuple[str, ...]
    value: Any

    def as_dict(self) -> Dict[str, Any]:
        return {
            "namespace": self.namespace,
            "key": self.key,
            "writer": self.writer,
            "turn": self.turn,
            "confidence": self.confidence,
            "tags": list(self.tags),
            "relevance": self.relevance,
            "matched_terms": list(self.matched_terms),
            "value": self.value,
        }


@dataclass
class AgentMemoryStore:
    """Small in-memory store with namespace ownership guards."""

    records: Dict[str, Dict[str, MemoryRecord]] = field(default_factory=dict)
    namespace_owners: Dict[str, str] = field(default_factory=dict)

    def upsert(self,
               namespace: str,
               key: str,
               value: Any,
               writer: str,
               turn: int,
               confidence: float = 1.0,
               tags: Iterable[str] = (),
               allow_cross_writer: bool = False) -> MemoryWriteResult:
        namespace = str(namespace)
        key = str(key)
        writer = str(writer)
        owner = self.namespace_owners.get(namespace)
        if owner is not None and owner != writer and not allow_cross_writer:
            return MemoryWriteResult(
                False,
                reason=f"namespace {namespace!r} owned by {owner!r}, not {writer!r}",
            )
        self.namespace_owners.setdefault(namespace, writer)

        bucket = self.records.setdefault(namespace, {})
        previous = bucket.get(key)
        if previous is not None and previous.writer != writer and not allow_cross_writer:
            return MemoryWriteResult(
                False,
                previous,
                f"memory key {namespace}:{key} owned by {previous.writer!r}",
            )
        record = MemoryRecord(
            namespace=namespace,
            key=key,
            value=value,
            writer=writer,
            turn=int(turn),
            confidence=max(0.0, min(1.0, float(confidence))),
            tags=tuple(str(t) for t in tags),
            version=(previous.version + 1) if previous else 1,
        )
        bucket[key] = record
        return MemoryWriteResult(True, record)

    def get(self, namespace: str, key: str, default: Any = None) -> Any:
        record = self.records.get(str(namespace), {}).get(str(key))
        return record.value if record is not None else default

    def query(self,
              namespace: Optional[str] = None,
              tags: Optional[Iterable[str]] = None,
              limit: int = 20) -> List[MemoryRecord]:
        wanted_tags = set(str(t) for t in (tags or ()))
        if namespace is not None:
            records = list(self.records.get(str(namespace), {}).values())
        else:
            records = [
                record
                for bucket in self.records.values()
                for record in bucket.values()
            ]
        if wanted_tags:
            records = [
                record for record in records
                if wanted_tags.intersection(record.tags)
            ]
        records.sort(key=lambda r: (r.turn, r.namespace, r.key, r.version), reverse=True)
        return records[:max(0, int(limit))]

    def query_relevant(self, query: MemoryQuery | Mapping[str, Any]) -> List[MemoryCue]:
        """Return compact records ranked for one recipient's jurisdiction."""
        q = _coerce_query(query)
        terms = _query_terms(q)
        scored: List[tuple[float, MemoryCue]] = []
        for record in self.query(limit=512):
            score, matched = _record_relevance(record, terms, q)
            if score <= 0.0:
                continue
            cue = MemoryCue(
                namespace=record.namespace,
                key=record.key,
                writer=record.writer,
                turn=record.turn,
                confidence=record.confidence,
                tags=record.tags,
                relevance=round(score, 4),
                matched_terms=tuple(sorted(matched)),
                value=_compact(record.value),
            )
            scored.append((score, cue))
        scored.sort(key=lambda item: (item[0], item[1].turn), reverse=True)
        return [cue for _score, cue in scored[:max(0, int(q.limit))]]

    def snapshot(self, limit: int = 24) -> Dict[str, Any]:
        return {
            "namespace_owners": dict(self.namespace_owners),
            "records": [record.as_dict() for record in self.query(limit=limit)],
        }


def _coerce_query(query: MemoryQuery | Mapping[str, Any]) -> MemoryQuery:
    if isinstance(query, MemoryQuery):
        return query
    return MemoryQuery(
        recipient=str(query.get("recipient") or "unknown"),
        departments=tuple(str(x) for x in query.get("departments", ()) if x),
        subdepartments=tuple(str(x) for x in query.get("subdepartments", ()) if x),
        purpose=str(query.get("purpose") or ""),
        tags=tuple(str(x) for x in query.get("tags", ()) if x),
        limit=int(query.get("limit", 6) or 6),
    )


def _query_terms(query: MemoryQuery) -> set[str]:
    raw = [
        query.recipient,
        *query.departments,
        *query.subdepartments,
        *query.tags,
        *_tokenize(query.purpose),
    ]
    aliases = {
        "settlement_planner": ("settlement", "expansion", "city", "settler", "interior"),
        "city_plan": ("city", "production", "growth", "governor", "interior"),
        "research_planner": ("science", "research", "tech"),
        "economy_planner": ("economy", "treasury", "gold", "production"),
        "defense_planner": ("defense", "military", "threat"),
        "diplomacy_review": ("diplomacy", "foreign", "trust", "threat"),
        "strategist": ("strategy", "council", "government", "objective"),
        "governor": ("city", "production", "growth", "interior"),
        "engineer": ("settlement", "worker", "infrastructure", "expansion"),
        "military": ("defense", "threat", "unit"),
        "science": ("science", "research", "tech"),
        "diplomat": ("diplomacy", "foreign", "trust"),
    }
    for item in list(raw):
        raw.extend(aliases.get(str(item), ()))
    return {term for term in (_normalize(x) for x in raw) if len(term) > 2}


def _record_relevance(record: MemoryRecord,
                      terms: set[str],
                      query: MemoryQuery) -> tuple[float, set[str]]:
    tag_terms = {_normalize(tag) for tag in record.tags}
    namespace_terms = set(_tokenize(record.namespace))
    writer_terms = set(_tokenize(record.writer))
    text_terms = set(_tokenize(_value_text(record.value)))
    matched = terms.intersection(tag_terms | namespace_terms | writer_terms | text_terms)
    direct = {_normalize(query.recipient), *(_normalize(t) for t in query.tags)}
    score = 0.0
    score += 2.0 * len(terms.intersection(tag_terms))
    score += 1.5 * len(terms.intersection(namespace_terms | writer_terms))
    score += 0.3 * len(terms.intersection(text_terms))
    if direct.intersection(tag_terms | namespace_terms | writer_terms):
        score += 2.0
    if "shared" in tag_terms or "council" in tag_terms or "strategy" in tag_terms:
        score += 0.4
    score += 0.8 * record.confidence
    score += min(0.5, max(0, record.turn) / 200.0)
    return score, matched


def _compact(value: Any, max_text: int = 700) -> Any:
    if isinstance(value, Mapping):
        out: Dict[str, Any] = {}
        for key, child in list(value.items())[:12]:
            out[str(key)] = _compact(child, max_text=max(80, max_text // 3))
        return out
    if isinstance(value, (list, tuple)):
        return [_compact(v, max_text=max(80, max_text // 3)) for v in list(value)[:8]]
    text = str(value)
    if len(text) <= max_text:
        return value
    return text[:max_text] + "...<memory truncated>"


def _value_text(value: Any) -> str:
    if isinstance(value, Mapping):
        return " ".join(f"{k} {_value_text(v)}" for k, v in list(value.items())[:24])
    if isinstance(value, (list, tuple, set)):
        return " ".join(_value_text(v) for v in list(value)[:24])
    return str(value or "")


def _tokenize(value: Any) -> List[str]:
    return [
        part
        for part in _normalize(value).replace(".", " ").replace(":", " ").split()
        if len(part) > 2
    ]


def _normalize(value: Any) -> str:
    return str(value or "").lower().replace("_", " ").replace("-", " ")
