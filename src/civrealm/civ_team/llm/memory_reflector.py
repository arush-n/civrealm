"""Local-LLM reflection memories for CivTeam workflow learning."""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional

from civrealm.civ_team.architecture.identity import ADA_COMPACT, CivilizationIdentity
from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig


@dataclass(frozen=True)
class MemoryPersona:
    persona_id: str
    name: str
    voice: str
    temperament: str
    doctrine_bias: Dict[str, float]
    divergence_axis: str
    identity: CivilizationIdentity

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryLineage:
    """Compact evolving identity built from prior episode memories."""

    episodes: int = 0
    doctrine_counts: Dict[str, int] = field(default_factory=dict)
    recent_tones: list[str] = field(default_factory=list)
    recent_kinds: list[str] = field(default_factory=list)
    recent_texts: list[str] = field(default_factory=list)

    def digest(self) -> Dict[str, Any]:
        dominant = ""
        if self.doctrine_counts:
            dominant = max(self.doctrine_counts, key=self.doctrine_counts.get)
        return {
            "episodes": self.episodes,
            "doctrine_counts": dict(sorted(self.doctrine_counts.items())),
            "dominant_doctrine": dominant,
            "identity_id": ADA_COMPACT.identity_id,
            "recent_tones": list(self.recent_tones[-4:]),
            "recent_kinds": list(self.recent_kinds[-4:]),
            "recent_memory_texts": list(self.recent_texts[-3:]),
        }

    def observe(self, payload: Mapping[str, Any], memory: Mapping[str, Any]) -> None:
        style = str(payload.get("chosen_style", "balanced"))
        self.episodes += 1
        self.doctrine_counts[style] = self.doctrine_counts.get(style, 0) + 1
        tone = str(memory.get("emotional_tone", "observant"))
        kind = str(memory.get("memory_kind", "chronicle"))
        text = str(memory.get("memory_text", "")).strip()
        self.recent_tones = (self.recent_tones + [tone])[-8:]
        self.recent_kinds = (self.recent_kinds + [kind])[-8:]
        if text:
            self.recent_texts = (self.recent_texts + [text])[-8:]


PERSONAS: Dict[str, MemoryPersona] = {
    "frontier_scribe": MemoryPersona(
        "frontier_scribe",
        "Ada Frontier Council",
        "practical, settlement-focused, careful with conflict",
        "curious builder that prefers compounding land and population",
        {"expansion": 0.18, "science": 0.05, "military": -0.08},
        "frontier expansion and settlement compounding",
        ADA_COMPACT,
    ),
    "iron_chancellor": MemoryPersona(
        "iron_chancellor",
        "Ada Iron Chancellery",
        "direct, security-first, opportunistic under pressure",
        "strategic realist that values deterrence and captured leverage",
        {"military": 0.18, "expansion": 0.04, "diplomacy": -0.05},
        "deterrence, controlled force, and security posture",
        ADA_COMPACT,
    ),
    "merchant_senate": MemoryPersona(
        "merchant_senate",
        "Ada Merchant Senate",
        "measured, trade-minded, stability-seeking",
        "coalition builder that values relations, markets, and research",
        {"diplomacy": 0.14, "science": 0.08, "military": -0.06},
        "trade, relation stability, and research compounding",
        ADA_COMPACT,
    ),
}
AGGRESSION_WORDS = ("seized", "captured", "conquered", "conquest", "attacked", "raided")
FRACTIONAL_CITY_RE = re.compile(r"\b\d+\.\d+\s+cities\b|\b\d+\.\d+\s+city\b")


def get_persona(persona_id: str) -> MemoryPersona:
    return PERSONAS.get(str(persona_id), PERSONAS["frontier_scribe"])


class LLMEpisodeMemoryProcessor:
    """Convert grounded episode facts into persona-shaped memories."""

    def __init__(self,
                 client: Optional[OllamaClient] = None,
                 *,
                 persona: MemoryPersona | str = "frontier_scribe"):
        self.persona = get_persona(persona) if isinstance(persona, str) else persona
        self.client = client or OllamaClient(_memory_config())
        self.lineage = MemoryLineage()

    def process_episode(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        enriched = _with_lineage(payload, self.lineage)
        try:
            data = self.client.chat_json(_messages(self.persona, enriched), temperature=0.35)
            memory = _normalize_memory(data, self.persona, "ollama")
            if not memory["memory_text"].strip():
                memory = _fallback_memory(enriched, self.persona, "ollama_partial")
            return self._finalize(memory, enriched)
        except Exception as exc:
            text_memory = self._text_reflection(enriched, exc)
            return text_memory or self._finalize(
                _fallback_memory(enriched, self.persona, f"ollama_error:{exc!r}"),
                enriched,
            )

    def _finalize(self, memory: Dict[str, Any],
                  payload: Mapping[str, Any]) -> Dict[str, Any]:
        memory = _grounded(memory, payload, self.persona)
        memory = _naturalized(memory, payload, self.persona)
        memory = _compacted(memory, payload, self.persona)
        memory = _diversified(memory, payload, self.persona)
        memory["lineage_before"] = payload.get("persona_history", {})
        self.lineage.observe(payload, memory)
        memory["lineage_after"] = self.lineage.digest()
        return memory

    def _text_reflection(self, payload: Mapping[str, Any], exc: Exception) -> Dict[str, Any]:
        if not hasattr(self.client, "chat"):
            return {}
        try:
            text = self.client.chat(
                _text_messages(self.persona, payload),
                json_format=False,
                temperature=0.45,
            )
        except Exception:
            return {}
        cleaned = _clean_text(text)
        if not cleaned:
            return {}
        fallback = _fallback_memory(payload, self.persona, f"ollama_text_after:{type(exc).__name__}")
        fallback["memory_text"] = cleaned
        fallback["lesson"] = cleaned
        return self._finalize(fallback, payload)


class DeterministicEpisodeMemoryProcessor:
    """Test/local fallback that still varies by persona and outcome."""

    def __init__(self, persona: MemoryPersona | str = "frontier_scribe"):
        self.persona = get_persona(persona) if isinstance(persona, str) else persona
        self.lineage = MemoryLineage()

    def process_episode(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        enriched = _with_lineage(payload, self.lineage)
        memory = _fallback_memory(enriched, self.persona, "deterministic")
        memory["lineage_before"] = enriched.get("persona_history", {})
        self.lineage.observe(enriched, memory)
        memory["lineage_after"] = self.lineage.digest()
        return memory


def _memory_config() -> OllamaConfig:
    return OllamaConfig(
        model=os.getenv("CIVTEAM_OLLAMA_MEMORY_MODEL", "qwen3.5:0.8b"),
        temperature=float(os.getenv("CIVTEAM_OLLAMA_MEMORY_TEMPERATURE", "0.35")),
        num_ctx=int(os.getenv("CIVTEAM_OLLAMA_MEMORY_NUM_CTX", "1536")),
        timeout=float(os.getenv("CIVTEAM_OLLAMA_MEMORY_TIMEOUT", "90")),
        think=False,
        keep_alive=os.getenv("CIVTEAM_OLLAMA_MEMORY_KEEP_ALIVE", "0s"),
    )


def _messages(persona: MemoryPersona,
              payload: Mapping[str, Any]) -> list[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You write one compact memory for a Civilization-style agent. "
                "Use only supplied facts. Do not invent map details. "
                "Return only one valid JSON object, no markdown."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Shared civilization identity: {persona.identity.as_dict()}\n"
                f"Persona perspective: {persona.as_dict()}\n"
                f"Intentional divergence axis: {persona.divergence_axis}\n"
                f"Council memory state: {payload.get('persona_history', {})}\n"
                f"Episode facts: {dict(payload)}\n"
                "Return keys: memory_kind, memory_text, lesson, emotional_tone, "
                "style_bias, tags, next_question, salience, facets. "
                "memory_kind must be one of chronicle, directive, warning, "
                "opportunity, treaty_note. Do not repeat any recent_memory_texts; "
                "if facts repeat, write what the repetition confirms or questions. "
                "memory_text must be natural language only: no labels, no "
                "field names, no 'key: value' phrasing, no bullet/list format. "
                "It should vary in wording across episodes, stay under 35 words, "
                "reflect the persona, and remain aligned with the shared identity. "
                "style_bias values must be numbers between -0.2 and 0.2. "
                "salience must be in [0,1]. facets must be a JSON object."
            ),
        },
    ]


def _text_messages(persona: MemoryPersona,
                   payload: Mapping[str, Any]) -> list[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Write one grounded memory sentence for a Civilization agent. "
                "No JSON, no markdown, no invented facts, no label prefixes."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Shared identity: {persona.identity.as_dict()}. "
                f"Persona voice: {persona.voice}. "
                f"Intentional divergence axis: {persona.divergence_axis}. "
                f"Temperament: {persona.temperament}. Facts: {dict(payload)}. "
                f"Prior memory state: {payload.get('persona_history', {})}. "
                "One sentence under 28 words."
            ),
        },
    ]


def _normalize_memory(data: Any,
                      persona: MemoryPersona,
                      source: str) -> Dict[str, Any]:
    item = data if isinstance(data, Mapping) else {}
    raw_bias = item.get("style_bias") or {}
    raw_facets = item.get("facets") or {}
    style_bias = {}
    if isinstance(raw_bias, Mapping):
        style_bias = {str(k): _clamp(v, -0.35, 0.35) for k, v in raw_bias.items()}
    memory_kind = _memory_kind(item.get("memory_kind"))
    return {
        "type": "persona_episode_memory",
        "source": source,
        "persona": persona.as_dict(),
        "identity": persona.identity.as_dict(),
        "divergence_axis": persona.divergence_axis,
        "memory_style": "natural_language",
        "memory_kind": memory_kind,
        "memory_text": str(item.get("memory_text") or item.get("lesson") or ""),
        "lesson": str(item.get("lesson") or item.get("memory_text") or ""),
        "emotional_tone": str(item.get("emotional_tone") or "observant"),
        "salience": _clamp(item.get("salience", 0.55), 0.0, 1.0),
        "style_bias": {**persona.doctrine_bias, **style_bias},
        "tags": [str(t) for t in item.get("tags", [])][:8],
        "next_question": str(item.get("next_question") or ""),
        "facets": _normalize_facets(raw_facets, memory_kind),
    }


def _fallback_memory(payload: Mapping[str, Any],
                     persona: MemoryPersona,
                     source: str) -> Dict[str, Any]:
    style = str(payload.get("chosen_style", "balanced"))
    reward = _float(payload.get("score_delta"))
    quest = str(payload.get("objective_id", "score_delta"))
    episode = payload.get("episode", "?")
    history = payload.get("persona_history") or {}
    count = int(_float(history.get("episodes")))
    components = ((payload.get("sim_details") or {}).get("quest") or {}).get("components") or {}
    settle_events = int(_float(components.get("settle_city_events")))
    aggro_events = int(_float(components.get("aggressive_military_events")))
    memory_kind = _fallback_kind(payload, reward)
    if reward >= 0:
        text = _natural_fallback_sentence(
            persona,
            episode=episode,
            style=style,
            quest=quest,
            reward=reward,
            settle_events=settle_events,
            aggro_events=aggro_events,
            variant=count,
            helped=True,
        )
        bias = {style: 0.08}
        tone = "reinforced"
    else:
        text = _natural_fallback_sentence(
            persona,
            episode=episode,
            style=style,
            quest=quest,
            reward=reward,
            settle_events=settle_events,
            aggro_events=aggro_events,
            variant=count,
            helped=False,
        )
        bias = {style: -0.08}
        tone = "cautious"
    return _normalize_memory({
        "memory_text": text,
        "lesson": text,
        "memory_kind": memory_kind,
        "emotional_tone": tone,
        "style_bias": bias,
        "tags": [quest, style, tone],
        "next_question": "Which doctrine matches this pressure next time?",
        "salience": 0.7 if reward >= 0 else 0.8,
        "facets": _fallback_facets(
            memory_kind,
            quest=quest,
            style=style,
            settle_events=settle_events,
            aggro_events=aggro_events,
            reward=reward,
        ),
    }, persona, source)


def _grounded(memory: Dict[str, Any],
              payload: Mapping[str, Any],
              persona: MemoryPersona) -> Dict[str, Any]:
    components = ((payload.get("sim_details") or {}).get("quest") or {}).get("components") or {}
    aggro = _float(components.get("aggressive_military_events"))
    text = str(memory.get("memory_text", "")).lower()
    flags = [
        word for word in AGGRESSION_WORDS
        if aggro <= 0 and word in text
    ]
    if FRACTIONAL_CITY_RE.search(text):
        flags.append("fractional_city_claim")
    if flags:
        fallback = _fallback_memory(
            payload,
            persona,
            f"grounded_fallback_after:{memory.get('source')}",
        )
        fallback["grounding_flags"] = flags
        return fallback
    memory["grounding_flags"] = []
    return memory


def _naturalized(memory: Dict[str, Any],
                 payload: Mapping[str, Any],
                 persona: MemoryPersona) -> Dict[str, Any]:
    text = str(memory.get("memory_text", "")).strip()
    if not _looks_formatted_memory(text):
        memory.setdefault("diversity_flags", [])
        return memory
    natural = dict(memory)
    natural["memory_text"] = _natural_memory_sentence(
        payload,
        persona,
        reason="formatted memory text",
    )
    natural["lesson"] = natural["memory_text"]
    flags = list(natural.get("diversity_flags") or [])
    flags.append("label_format_rewrite")
    natural["diversity_flags"] = flags
    facets = dict(natural.get("facets") or {})
    facets["rewrite_reason"] = "memory_text looked schema-formatted"
    natural["facets"] = facets
    return natural


def _compacted(memory: Dict[str, Any],
               payload: Mapping[str, Any],
               persona: MemoryPersona) -> Dict[str, Any]:
    text = str(memory.get("memory_text", "")).strip()
    if _word_count(text) <= 45:
        memory.setdefault("diversity_flags", [])
        return memory
    compacted = dict(memory)
    compacted["memory_text"] = _compact_update_text(payload, persona)
    compacted["lesson"] = compacted["memory_text"]
    flags = list(compacted.get("diversity_flags") or [])
    flags.append("overlong_compaction")
    compacted["diversity_flags"] = flags
    facets = dict(compacted.get("facets") or {})
    facets["rewrite_reason"] = "memory_text exceeded 45 words"
    compacted["facets"] = facets
    return compacted


def _diversified(memory: Dict[str, Any],
                 payload: Mapping[str, Any],
                 persona: MemoryPersona) -> Dict[str, Any]:
    history = payload.get("persona_history") or {}
    recent = history.get("recent_memory_texts") or []
    text = str(memory.get("memory_text", "")).strip()
    if not text or not _near_duplicate(text, recent):
        memory.setdefault("diversity_flags", [])
        return memory

    rewritten = dict(memory)
    rewritten["memory_text"] = _pattern_update_text(payload, persona, history)
    rewritten["lesson"] = rewritten["memory_text"]
    flags = list(rewritten.get("diversity_flags") or [])
    flags.append("near_duplicate_rewrite")
    rewritten["diversity_flags"] = flags
    facets = dict(rewritten.get("facets") or {})
    facets["repeat_count_before"] = int(_float(history.get("episodes")))
    facets["rewrite_reason"] = "recent memory text was too similar"
    rewritten["facets"] = facets
    return rewritten


def _near_duplicate(text: str, recent_texts: Any) -> bool:
    if not isinstance(recent_texts, list):
        return False
    current = _tokens(text)
    if not current:
        return False
    for prior in recent_texts:
        prior_text = str(prior or "")
        if _clean_text(prior_text).lower() == _clean_text(text).lower():
            return True
        prior_tokens = _tokens(prior_text)
        if not prior_tokens:
            continue
        overlap = len(current & prior_tokens) / max(1, len(current | prior_tokens))
        if overlap >= 0.82:
            return True
    return False


def _pattern_update_text(payload: Mapping[str, Any],
                         persona: MemoryPersona,
                         history: Mapping[str, Any]) -> str:
    style = str(payload.get("chosen_style", "balanced"))
    quest = str(payload.get("objective_id", "score_delta"))
    episode = payload.get("episode", "?")
    reward = _float(payload.get("score_delta"))
    count = int(_float(history.get("episodes")))
    components = ((payload.get("sim_details") or {}).get("quest") or {}).get("components") or {}
    cities = _float(components.get("city_gain"))
    style_text = _human_label(style)
    quest_text = _human_label(quest)
    city_text = _natural_number(cities)
    patterns = (
        (
            f"{persona.name} treats episode {episode} as another sign that "
            f"{style_text} still supports {quest_text} while bottlenecks deserve watch."
        ),
        (
            f"{persona.name} reads episode {episode} as confirmation that "
            f"{style_text} has worked {count + 1} times for {quest_text}, reward {reward:.1f}."
        ),
        (
            f"{persona.name} updates its doctrine because {style_text} kept adding "
            f"ground for {quest_text}, including {city_text} net cities."
        ),
    )
    return patterns[count % len(patterns)]


def _compact_update_text(payload: Mapping[str, Any],
                         persona: MemoryPersona) -> str:
    style = str(payload.get("chosen_style", "balanced"))
    quest = str(payload.get("objective_id", "score_delta"))
    episode = payload.get("episode", "?")
    reward = _float(payload.get("score_delta"))
    components = ((payload.get("sim_details") or {}).get("quest") or {}).get("components") or {}
    cities = _float(components.get("city_gain"))
    aggro = int(_float(components.get("aggressive_military_events")))
    return (
        f"{persona.name} remembers that episode {episode} let {_human_label(style)} advance "
        f"{_human_label(quest)} by {reward:.1f}, adding {_natural_number(cities)} net cities with {aggro} aggressive events."
    )


def _tokens(text: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    return {part for part in cleaned.split() if len(part) > 2}


def _with_lineage(payload: Mapping[str, Any],
                  lineage: MemoryLineage) -> Dict[str, Any]:
    enriched = dict(payload)
    enriched.setdefault("persona_history", lineage.digest())
    return enriched


def _memory_kind(value: Any) -> str:
    text = str(value or "chronicle").strip().lower()
    if text in {"chronicle", "directive", "warning", "opportunity", "treaty_note"}:
        return text
    return "chronicle"


def _natural_fallback_sentence(persona: MemoryPersona,
                               *,
                               episode: Any,
                               style: str,
                               quest: str,
                               reward: float,
                               settle_events: int,
                               aggro_events: int,
                               variant: int,
                               helped: bool) -> str:
    quest_text = _human_label(quest)
    style_text = _human_label(style)
    if helped:
        variants = (
            (
                f"{persona.name} remembers episode {episode} as evidence that "
                f"{style_text} served {quest_text} with {settle_events} settlement moves."
            ),
            (
                f"{persona.name} carries forward a calm lesson from episode {episode}, "
                f"where {style_text} gained {reward:.1f} without relying on invented facts."
            ),
            (
                f"{persona.name} keeps {style_text} in the council's living memory "
                f"after {quest_text} improved with {aggro_events} aggressive events."
            ),
        )
    else:
        variants = (
            (
                f"{persona.name} remembers episode {episode} as a warning that "
                f"{style_text} did not move {quest_text} far enough."
            ),
            (
                f"{persona.name} leaves a cautious note that {style_text} lost ground "
                f"for {quest_text} despite the council's intent."
            ),
            (
                f"{persona.name} keeps the setback from episode {episode} visible "
                f"so future councils question {style_text} under similar pressure."
            ),
        )
    return variants[int(variant) % len(variants)]


def _looks_formatted_memory(text: str) -> bool:
    stripped = str(text or "").strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    if stripped.startswith(("-", "*", "1.")):
        return True
    if "_" in stripped:
        return True
    if lowered.startswith(("memory:", "lesson:", "observation:", "episode facts:")):
        return True
    first_clause = stripped.split(".", 1)[0]
    return ":" in first_clause and len(first_clause.split()) <= 12


def _natural_memory_sentence(payload: Mapping[str, Any],
                             persona: MemoryPersona,
                             *,
                             reason: str) -> str:
    style = str(payload.get("chosen_style", "balanced"))
    quest = str(payload.get("objective_id", "score_delta"))
    episode = payload.get("episode", "?")
    reward = _float(payload.get("score_delta"))
    return (
        f"{persona.name} keeps episode {episode} as a grounded memory where "
        f"{_human_label(style)} changed {_human_label(quest)} by {reward:.1f}, with divergence limited to "
        f"{persona.divergence_axis}."
    )


def _fallback_kind(payload: Mapping[str, Any], reward: float) -> str:
    objective = str(payload.get("objective_id", "score_delta"))
    if reward < 0:
        return "warning"
    if objective == "peaceful_expansion":
        return "chronicle"
    if objective == "conquest_expansion":
        return "directive"
    if objective == "territorial_expansion":
        return "opportunity"
    return "chronicle"


def _fallback_facets(memory_kind: str, **payload: Any) -> Dict[str, Any]:
    base = {
        "objective": str(payload.get("quest", "score_delta")),
        "style": str(payload.get("style", "balanced")),
        "reward": round(_float(payload.get("reward")), 3),
    }
    if memory_kind == "warning":
        base["risk"] = "objective underperformed"
    elif memory_kind == "directive":
        base["next_posture"] = "apply pressure"
    elif memory_kind == "opportunity":
        base["opening"] = "territory available"
    else:
        base["settlement_events"] = int(_float(payload.get("settle_events")))
    base["aggressive_events"] = int(_float(payload.get("aggro_events")))
    return base


def _normalize_facets(raw_facets: Any, memory_kind: str) -> Dict[str, Any]:
    facets: Dict[str, Any] = {}
    if isinstance(raw_facets, Mapping):
        facets = {str(k): v for k, v in raw_facets.items()}
    facets.setdefault("kind", memory_kind)
    return facets


def _clamp(value: Any, low: float, high: float) -> float:
    return max(low, min(high, _float(value)))


def _clean_text(text: Any) -> str:
    line = " ".join(str(text).replace("\n", " ").split())
    for marker in ("```", "{", "}"):
        line = line.replace(marker, "")
    return line.strip()[:240]


def _word_count(text: str) -> int:
    return len(str(text).split())


def _human_label(value: Any) -> str:
    return str(value or "").replace("_", " ").strip()


def _natural_number(value: Any) -> str:
    number = _float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.1f}"


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
