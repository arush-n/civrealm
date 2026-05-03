"""Compact per-rival dossier for the strategist prompt.

Generic relation_summary lists every visible civ in one line each. Tiny local
models attend better to dense, focused signal: this file builds a dossier of
ONLY the highest-threat rival, with threat trend and recent evidence. It also
exposes a list-form helper so callers can pick a specific player_id.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional


_TREND_WINDOW = 4


def primary_rival_dossier(blackboard: Any, *,
                          player_id: Optional[int] = None) -> str:
    """Render a compact dossier for the most threatening visible rival.

    Returns an empty string when no rival is visible. Dossier is one paragraph
    of dense facts (threat, units, cities, stance, recent evidence, trend),
    intentionally short so it can be prepended to a small-model prompt without
    crowding out the action surface.
    """
    relations = getattr(blackboard, "foreign_relations", {}) or {}
    rival_id = player_id if player_id is not None else _select_top_threat(relations)
    if rival_id is None:
        return ""
    relation = relations.get(rival_id) or relations.get(str(rival_id))
    if relation is None:
        return ""

    threat_trend = _threat_trend(blackboard, rival_id)
    threat = float(_attr(relation, "threat", 0.0))
    trust = float(_attr(relation, "trust", 0.5))
    units = int(_attr(relation, "visible_units", 0))
    cities = int(_attr(relation, "visible_cities", 0))
    stance = str(_attr(relation, "stance", "unknown"))
    strategy = str(_attr(relation, "strategy", "cautious_probe"))
    state = str(_attr(relation, "diplomatic_state", "unknown"))
    evidence = list(_attr(relation, "evidence", []) or [])[:3]

    lines = [
        f"Primary rival dossier P{rival_id}:",
        (
            f"  state={state} stance={stance} strategy={strategy} "
            f"threat={threat:.2f} trust={trust:.2f} "
            f"visible_units={units} visible_cities={cities} trend={threat_trend}"
        ),
    ]
    if evidence:
        lines.append("  evidence: " + " | ".join(str(item) for item in evidence))
    beliefs = _opponent_belief(blackboard, rival_id)
    if beliefs:
        lines.append("  beliefs: " + beliefs)
    return "\n".join(lines)


def all_rival_dossiers(blackboard: Any, *, limit: int = 3) -> List[str]:
    relations = getattr(blackboard, "foreign_relations", {}) or {}
    if not relations:
        return []
    ranked = sorted(
        relations.items(),
        key=lambda item: -float(_attr(item[1], "threat", 0.0)),
    )[:limit]
    return [
        primary_rival_dossier(blackboard, player_id=_safe_int(player_id))
        for player_id, _rel in ranked
        if _safe_int(player_id) is not None
    ]


def _select_top_threat(relations: Mapping[Any, Any]) -> Optional[int]:
    if not relations:
        return None
    best_id: Optional[int] = None
    best_threat = -1.0
    for player_id, relation in relations.items():
        pid = _safe_int(player_id)
        if pid is None:
            continue
        threat = float(_attr(relation, "threat", 0.0))
        if threat > best_threat:
            best_threat = threat
            best_id = pid
    return best_id


def _threat_trend(blackboard: Any, rival_id: int) -> str:
    memory = getattr(blackboard, "memory", None)
    if memory is None or not hasattr(memory, "query"):
        return "flat"
    try:
        records = memory.query(
            namespace="foreign_relations.threats",
            limit=_TREND_WINDOW,
        )
    except Exception:
        return "flat"
    samples = []
    for record in records:
        value = getattr(record, "value", None)
        if not isinstance(value, dict):
            continue
        if int(value.get("player_id", -1)) != int(rival_id):
            continue
        samples.append((int(value.get("turn", getattr(record, "turn", 0)) or 0),
                        float(value.get("threat", 0.0))))
    if len(samples) < 2:
        return "flat"
    samples.sort(key=lambda row: row[0])
    delta = samples[-1][1] - samples[0][1]
    if delta > 0.1:
        return "rising"
    if delta < -0.1:
        return "easing"
    return "flat"


def _opponent_belief(blackboard: Any, rival_id: int) -> str:
    beliefs = getattr(blackboard, "opponent_beliefs", {}) or {}
    if not isinstance(beliefs, Mapping):
        return ""
    row = beliefs.get(rival_id) or beliefs.get(str(rival_id))
    if not isinstance(row, Mapping):
        return ""
    bits: List[str] = []
    for key in ("predicted_doctrine", "predicted_action", "confidence"):
        if key in row:
            bits.append(f"{key}={row[key]}")
    return ", ".join(bits)


def _attr(obj: Any, key: str, default: Any) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
