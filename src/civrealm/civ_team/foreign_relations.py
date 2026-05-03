"""Grounded opponent-belief and diplomacy helpers for CivTeam.

The LLM should reason over compact game facts, not over raw vibes. This module
turns visible Freeciv state into a small repeated-game relation model that the
strategist, diplomat, arbiter traces, and later tensor policies can share.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from civrealm.freeciv.players.player_const import ATTITUDE_TXT, DS_TXT


COOPERATIVE_STATES = ("alliance", "peace", "ceasefire", "cease fire", "team")
HOSTILE_STATES = ("war", "hostile", "enemy")
DEESCALATION_WORDS = (
    "peace",
    "ceasefire",
    "cease fire",
    "accept treaty",
    "meet",
    "withdraw",
    "cancel pact",
)
CONCESSION_WORDS = (
    "sharemap",
    "share map",
    "shareseamap",
    "vision",
    "trade tech",
    "give tech",
    "give gold",
    "give city",
)
COOPERATION_WORDS = (
    "alliance",
    "embassy",
    "trade",
    "sharemap",
    "share map",
    "vision",
)
AGGRESSION_WORDS = ("declare war", "cancel pact", "remove clause")


@dataclass
class ForeignRelation:
    """Compact state for one visible external civilization."""

    player_id: int
    score: float = 0.0
    is_alive: bool = True
    diplomatic_state: str = "unknown"
    love: float = 0.0
    visible_units: int = 0
    visible_cities: int = 0
    threat: float = 0.0
    trust: float = 0.5
    stance: str = "unknown"
    strategy: str = "cautious_probe"
    last_seen_turn: int = 0
    evidence: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def update_foreign_relations(blackboard: Any,
                             info: Mapping[str, Any],
                             observation: Any) -> Dict[int, ForeignRelation]:
    """Refresh blackboard relation state from live observation/info."""
    turn = _safe_int((info or {}).get("turn", getattr(blackboard, "turn", 0)), 0)
    own_player_id = _own_player_id(blackboard, info)
    players = _entity_records(info, observation, "others_player", own_player_id)
    units = _entity_records(info, observation, "others_unit", own_player_id)
    cities = _entity_records(info, observation, "others_city", own_player_id)

    previous = getattr(blackboard, "foreign_relations", {}) or {}
    player_ids = set(_player_ids_from_records(players))
    player_ids.update(_owners_from_records(units, own_player_id))
    player_ids.update(_owners_from_records(cities, own_player_id))
    player_ids.update(_safe_int(k, None) for k in previous.keys())
    player_ids.discard(None)

    relations: Dict[int, ForeignRelation] = {}
    for player_id in sorted(player_ids):
        rec = _record_for_player(players, player_id)
        prior = previous.get(player_id)
        last_seen_turn = turn if rec else getattr(prior, "last_seen_turn", turn)
        relation = _relation_from_record(
            player_id=player_id,
            rec=rec,
            previous=prior,
            turn=last_seen_turn,
        )
        relation.visible_units = _count_owned(units, player_id)
        relation.visible_cities = _count_owned(cities, player_id)
        relation.threat, relation.trust, relation.stance, relation.strategy = (
            _game_theory_assessment(relation)
        )
        relation.evidence = _evidence(relation)
        relations[player_id] = relation
        _record_threat_memory(blackboard, relation, turn)

    if hasattr(blackboard, "set_shared_state"):
        blackboard.set_shared_state("foreign_relations", relations, "env")
    else:
        blackboard.foreign_relations = relations
    _sync_goal_stance(blackboard)
    return relations


def _record_threat_memory(blackboard: Any,
                          relation: ForeignRelation,
                          turn: int) -> None:
    if not hasattr(blackboard, "write_memory"):
        return
    blackboard.write_memory(
        namespace="foreign_relations.threats",
        key=f"{relation.player_id}:{turn}",
        value={
            "player_id": relation.player_id,
            "threat": relation.threat,
            "turn": turn,
        },
        writer="foreign_relations",
        tags=["foreign_relations", "threat", f"player:{relation.player_id}"],
        allow_cross_writer=True,
    )


def relation_summary(relations: Mapping[int, Any],
                     limit: int = 5) -> str:
    if not relations:
        return "(no visible foreign civilizations)"
    rows = []
    for player_id, relation in sorted(
        relations.items(),
        key=lambda item: (
            -_relation_attr(item[1], "threat", 0.0),
            item[0],
        ),
    )[:limit]:
        rows.append(
            f"P{player_id}: state={_relation_attr(relation, 'diplomatic_state', 'unknown')} "
            f"stance={_relation_attr(relation, 'stance', 'unknown')} "
            f"strategy={_relation_attr(relation, 'strategy', 'cautious_probe')} "
            f"threat={_relation_attr(relation, 'threat', 0.0):.2f} "
            f"trust={_relation_attr(relation, 'trust', 0.5):.2f} "
            f"visible_units={_relation_attr(relation, 'visible_units', 0)} "
            f"visible_cities={_relation_attr(relation, 'visible_cities', 0)}"
        )
    return "\n".join(f"- {row}" for row in rows)


def foreign_relations_as_dict(relations: Mapping[int, Any]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for key, relation in (relations or {}).items():
        try:
            player_id = int(key)
        except (TypeError, ValueError):
            continue
        if hasattr(relation, "as_dict"):
            out[player_id] = relation.as_dict()
        elif isinstance(relation, dict):
            out[player_id] = dict(relation)
    return out


def infer_diplomacy_target(actor_id: Any,
                           action_name: str,
                           relations: Mapping[int, Any],
                           own_player_id: Optional[int] = None) -> Optional[int]:
    relation_ids = {int(k) for k in (relations or {}).keys()}
    actor_int = _safe_int(actor_id, None)
    if actor_int in relation_ids:
        return actor_int
    for candidate in _numbers(action_name):
        if candidate == own_player_id:
            continue
        if candidate in relation_ids:
            return candidate
    return actor_int if actor_int is not None and actor_int != own_player_id else None


def diplomacy_grounding(action_name: str,
                        relation: Optional[Any]) -> Tuple[bool, str, str]:
    """Return whether a diplomacy action is game-theoretically admissible."""
    kind = diplomacy_action_kind(action_name)
    if relation is None:
        if kind == "aggression":
            return False, kind, "no relation evidence for aggression"
        return True, kind, "no relation evidence; only non-aggressive action"

    stance = _relation_attr(relation, "stance", "unknown")
    threat = _relation_attr(relation, "threat", 0.0)
    trust = _relation_attr(relation, "trust", 0.5)
    if stance == "hostile":
        if kind in {"deescalation", "defensive"}:
            return True, kind, "hostile relation: deescalation/defense is grounded"
        if kind == "concession":
            return False, kind, "hostile relation: unilateral concession is unsafe"
        if kind == "cooperation" and threat >= 0.65:
            return False, kind, "hostile high-threat relation: cooperation needs trust first"
    if stance == "cooperative":
        if kind == "aggression":
            return False, kind, "cooperative relation: aggression breaks reciprocity"
        return True, kind, "cooperative relation: reciprocal cooperation is grounded"
    if stance == "wary":
        if kind in {"deescalation", "defensive", "neutral"}:
            return True, kind, "wary relation: low-risk move is grounded"
        if kind == "concession" and trust < 0.65:
            return False, kind, "wary relation: trust too low for concession"
    if kind == "aggression" and threat < 0.7:
        return False, kind, "aggression requires clear threat evidence"
    return True, kind, "action matches current relation evidence"


def diplomacy_action_kind(action_name: str) -> str:
    norm = _norm(action_name)
    if any(word in norm for word in DEESCALATION_WORDS):
        return "deescalation"
    if any(word in norm for word in CONCESSION_WORDS):
        return "concession"
    if any(word in norm for word in COOPERATION_WORDS):
        return "cooperation"
    if any(word in norm for word in AGGRESSION_WORDS):
        return "aggression"
    if "accept" in norm or "meet" in norm:
        return "neutral"
    return "neutral"


def rank_diplomacy_actions(legal: Iterable[str],
                           relation: Optional[Any]) -> List[Tuple[float, str, str]]:
    ranked: List[Tuple[float, str, str]] = []
    for action in legal:
        grounded, kind, reason = diplomacy_grounding(action, relation)
        if not grounded:
            continue
        score = _base_action_score(kind)
        if relation is not None:
            stance = _relation_attr(relation, "stance", "unknown")
            if stance == "hostile" and kind == "deescalation":
                score += 0.25
            elif stance == "cooperative" and kind in {"cooperation", "deescalation"}:
                score += 0.20
            elif stance == "wary" and kind in {"deescalation", "neutral"}:
                score += 0.15
        ranked.append((score, action, reason))
    return sorted(ranked, key=lambda item: item[0], reverse=True)


def relation_for_target(relations: Mapping[int, Any],
                        target_player_id: Optional[int]) -> Optional[Any]:
    if target_player_id is None:
        return None
    return (relations or {}).get(target_player_id)


def _sync_goal_stance(blackboard: Any) -> None:
    goals = getattr(blackboard, "goals", None)
    relations = getattr(blackboard, "foreign_relations", {}) or {}
    if goals is None:
        return
    if relations:
        goals.stance = {
            int(player_id): _relation_attr(relation, "stance", "unknown")
            for player_id, relation in relations.items()
        }
        highest = max(
            relations.values(),
            key=lambda relation: _relation_attr(relation, "threat", 0.0),
        )
        if _relation_attr(highest, "threat", 0.0) >= 0.35:
            goals.primary_rival_player_id = int(_relation_attr(highest, "player_id", -1))


def _relation_from_record(player_id: int,
                          rec: Mapping[str, Any],
                          previous: Optional[Any],
                          turn: int) -> ForeignRelation:
    prev = previous if isinstance(previous, ForeignRelation) else None
    score = _numeric_field(rec, "score", prev.score if prev else 0.0)
    love = _numeric_field(rec, "love", prev.love if prev else 0.0)
    alive = _bool_field(rec, "is_alive", prev.is_alive if prev else True)
    state = _state_field(rec, prev.diplomatic_state if prev else "unknown")
    return ForeignRelation(
        player_id=player_id,
        score=score,
        is_alive=alive,
        diplomatic_state=state,
        love=love,
        last_seen_turn=turn,
    )


def _game_theory_assessment(relation: ForeignRelation) -> Tuple[float, float, str, str]:
    state = _norm(relation.diplomatic_state)
    threat = 0.0
    trust = 0.50
    if any(word in state for word in HOSTILE_STATES):
        threat += 0.45
        trust -= 0.30
    if any(word in state for word in COOPERATIVE_STATES):
        threat -= 0.10
        trust += 0.20
    threat += min(0.40, relation.visible_units * 0.10 + relation.visible_cities * 0.08)
    if relation.love < -20:
        threat += 0.15
        trust -= 0.15
    elif relation.love > 20:
        threat -= 0.05
        trust += 0.15
    if not relation.is_alive:
        threat = 0.0
        trust = 0.0

    threat = _clip01(threat)
    trust = _clip01(trust)
    if threat >= 0.70 or any(word in state for word in HOSTILE_STATES):
        stance = "hostile"
        strategy = "deter_and_deescalate"
    elif trust >= 0.70 and any(word in state for word in COOPERATIVE_STATES):
        stance = "cooperative"
        strategy = "reciprocal_cooperation"
    elif threat >= 0.35:
        stance = "wary"
        strategy = "watchful_trade"
    else:
        stance = "neutral"
        strategy = "cautious_probe"
    return threat, trust, stance, strategy


def _evidence(relation: ForeignRelation) -> List[str]:
    evidence = [f"diplomatic_state={relation.diplomatic_state}"]
    if relation.visible_units:
        evidence.append(f"visible_units={relation.visible_units}")
    if relation.visible_cities:
        evidence.append(f"visible_cities={relation.visible_cities}")
    if relation.love:
        evidence.append(f"love={relation.love:g}")
    return evidence


def _entity_records(info: Mapping[str, Any],
                    observation: Any,
                    kind: str,
                    own_player_id: Optional[int] = None) -> Dict[Any, Dict[str, Any]]:
    obs = observation if isinstance(observation, dict) else {}
    if isinstance(obs.get(kind), dict):
        return {
            k: v for k, v in (obs.get(kind) or {}).items()
            if isinstance(v, dict)
        }
    raw_kind = _raw_kind(kind)
    if raw_kind and isinstance(obs.get(raw_kind), dict):
        return _raw_other_records(obs, raw_kind, own_player_id)
    llm_info = (info or {}).get("llm_info") or {}
    section = llm_info.get(kind, {}) if isinstance(llm_info, dict) else {}
    if not isinstance(section, dict):
        return {}
    inner = section.get(f"{kind}_dict", section)
    if isinstance(inner, dict):
        return {k: v for k, v in inner.items() if isinstance(v, dict)}
    return {}


def _raw_kind(kind: str) -> Optional[str]:
    return {
        "others_player": "player",
        "others_unit": "unit",
        "others_city": "city",
    }.get(kind)


def _raw_other_records(obs: Mapping[str, Any],
                       raw_kind: str,
                       own_player_id: Optional[int]) -> Dict[Any, Dict[str, Any]]:
    records = {
        k: dict(v) for k, v in (obs.get(raw_kind) or {}).items()
        if isinstance(v, dict)
    }
    if raw_kind == "player":
        out = {}
        for key, rec in records.items():
            player_id = _safe_int(rec.get("player_id", rec.get("playerno", key)), None)
            if player_id is None or player_id == own_player_id:
                continue
            rec["player_id"] = player_id
            rec.update(_dipl_state_for_player(obs, player_id))
            out[player_id] = rec
        return out
    return {
        key: rec for key, rec in records.items()
        if _safe_int(rec.get("owner"), None) != own_player_id
    }


def _dipl_state_for_player(obs: Mapping[str, Any], player_id: int) -> Dict[str, Any]:
    dipl = (obs.get("dipl") or {}).get(player_id, {})
    if not isinstance(dipl, dict):
        return {}
    state = dipl.get("diplomatic_state")
    if isinstance(state, int) and 0 <= state < len(DS_TXT):
        return {"diplomatic_state": DS_TXT[state]}
    if state is not None:
        return {"diplomatic_state": state}
    return {}


def _player_ids_from_records(records: Mapping[Any, Mapping[str, Any]]) -> List[int]:
    out = []
    for key, rec in records.items():
        player_id = _safe_int(
            rec.get("player_id", rec.get("id", key)) if isinstance(rec, dict) else key,
            None,
        )
        if player_id is None:
            nums = _numbers(str(key))
            player_id = nums[-1] if nums else None
        if player_id is not None:
            out.append(player_id)
    return out


def _owners_from_records(records: Mapping[Any, Mapping[str, Any]],
                         own_player_id: Optional[int]) -> List[int]:
    out = []
    for rec in records.values():
        owner = _safe_int((rec or {}).get("owner"), None)
        if owner is not None and owner != own_player_id:
            out.append(owner)
    return out


def _record_for_player(records: Mapping[Any, Mapping[str, Any]],
                       player_id: int) -> Dict[str, Any]:
    for key, rec in records.items():
        rec_id = _safe_int((rec or {}).get("player_id", (rec or {}).get("id", key)), None)
        if rec_id == player_id:
            return dict(rec)
        nums = _numbers(str(key))
        if nums and nums[-1] == player_id:
            return dict(rec)
    return {}


def _count_owned(records: Mapping[Any, Mapping[str, Any]], player_id: int) -> int:
    return sum(1 for rec in records.values() if _safe_int((rec or {}).get("owner"), None) == player_id)


def _own_player_id(blackboard: Any, info: Mapping[str, Any]) -> Optional[int]:
    value = (info or {}).get("my_player_id", getattr(blackboard, "civ_id", None))
    return _safe_int(value, None)


def _state_field(rec: Mapping[str, Any], default: str) -> str:
    for key in ("diplomatic_state", "state", "diplstate", "dipl_state"):
        value = (rec or {}).get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, (int, float)):
            return str(int(value))
        if isinstance(value, list):
            idx = _one_hot_index(value)
            if idx is not None:
                return f"state_{idx}"
    return default


def _numeric_field(rec: Mapping[str, Any], key: str, default: float) -> float:
    value = (rec or {}).get(key, default)
    if key == "love" and isinstance(value, str):
        return _love_text_to_score(value, default)
    if isinstance(value, list):
        nums = [float(x) for x in value if isinstance(x, (int, float))]
        if not nums:
            return default
        return nums[0] if len(nums) == 1 else max(nums)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _love_text_to_score(value: str, default: float) -> float:
    lowered = value.lower().strip()
    for idx, label in enumerate(ATTITUDE_TXT):
        if lowered == label.lower():
            midpoint = (len(ATTITUDE_TXT) - 1) / 2.0
            return (idx - midpoint) * 20.0
    return default


def _bool_field(rec: Mapping[str, Any], key: str, default: bool) -> bool:
    value = (rec or {}).get(key, default)
    if isinstance(value, list):
        idx = _one_hot_index(value)
        return bool(idx) if idx is not None else default
    if isinstance(value, str):
        return value.lower() not in {"false", "0", "dead", "no"}
    return bool(value)


def _one_hot_index(values: List[Any]) -> Optional[int]:
    numeric = [float(v) for v in values if isinstance(v, (int, float))]
    if not numeric:
        return None
    return max(range(len(numeric)), key=lambda i: numeric[i])


def _base_action_score(kind: str) -> float:
    return {
        "deescalation": 0.78,
        "cooperation": 0.66,
        "defensive": 0.60,
        "neutral": 0.50,
        "concession": 0.40,
        "aggression": 0.20,
    }.get(kind, 0.35)


def _relation_attr(relation: Any, key: str, default: Any) -> Any:
    if hasattr(relation, key):
        return getattr(relation, key)
    if isinstance(relation, dict):
        return relation.get(key, default)
    return default


def _numbers(text: str) -> List[int]:
    return [int(x) for x in re.findall(r"\d+", str(text or ""))]


def _norm(text: Any) -> str:
    return str(text or "").lower().replace("_", " ")


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _safe_int(value: Any, default: Optional[int]) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
