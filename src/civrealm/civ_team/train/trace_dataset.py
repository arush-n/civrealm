"""Trace datasets for low-compute CivTeam distillation.

These utilities train from JSONL smoke traces instead of launching Freeciv.
They are intentionally small: traces become state/proposal feature vectors that
can warm-start routers, arbiters, or source priors before expensive PPO runs.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Sequence


ROLE_ORDER = [
    "military",
    "diplomat",
    "governor",
    "engineer",
    "science",
    "economy",
    "utility",
    "strategist",
    "unknown",
]

SOURCE_ORDER = ["llm", "tensor_policy", "heuristic", "utility", "unknown"]
CTRL_ORDER = ["unit", "city", "tech", "gov", "dipl", "player", "unknown"]

STATE_FEATURE_NAMES = (
    [f"ctrl.{name}" for name in CTRL_ORDER]
    + [
        "turn_log",
        "proposal_count_log",
        "goal.expansion",
        "goal.military",
        "goal.tech",
        "goal.diplomacy",
        "foreign.max_threat",
        "foreign.mean_trust",
        "front.max_threat",
        "flag.need_defense",
        "flag.need_diplomacy",
    ]
)

PROPOSAL_FEATURE_NAMES = (
    STATE_FEATURE_NAMES
    + [f"role.{name}" for name in ROLE_ORDER]
    + [f"source.{name}" for name in SOURCE_ORDER]
    + [
        "score",
        "urgency",
        "action.hash01",
    ]
)


@dataclass(frozen=True)
class TraceExample:
    state_features: List[float]
    proposal_features: List[float]
    role_index: int
    source_index: int
    action_bucket: int
    record: Dict[str, Any]


def load_trace_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def iter_action_records(records: Iterable[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
    for record in records:
        if record.get("type", "action") == "action" and record.get("action"):
            yield record


def records_to_examples(records: Iterable[Dict[str, Any]]) -> List[TraceExample]:
    return [record_to_example(record) for record in iter_action_records(records)]


def record_to_example(record: Dict[str, Any]) -> TraceExample:
    role = str(record.get("role") or "unknown")
    source = str(record.get("source") or "unknown")
    action = record.get("action") or {}
    action_name = str(action.get("action_name") or "")
    action_bucket = _bucket(action_name)
    state = state_features_from_record(record)
    proposal = proposal_features_from_record(record, state_features=state)
    return TraceExample(
        state_features=state,
        proposal_features=proposal,
        role_index=_index_or_unknown(role, ROLE_ORDER),
        source_index=_index_or_unknown(source, SOURCE_ORDER),
        action_bucket=action_bucket,
        record=dict(record),
    )


def state_features_from_record(record: Dict[str, Any]) -> List[float]:
    action = record.get("action") or {}
    ctrl_type = str(action.get("ctrl_type") or "unknown")
    goal = record.get("goal") or {}
    foreign = _foreign_summary(record.get("foreign_relations") or {})
    fronts = record.get("fronts") or {}
    flags = record.get("strategic_flags") or {}
    features: List[float] = []
    features.extend(_one_hot(ctrl_type, CTRL_ORDER))
    features.extend([
        _log1p(record.get("turn", 0)) / 10.0,
        _log1p(record.get("proposal_count", 0)) / 5.0,
        _float(goal.get("expansion", goal.get("expansion_weight", 0.25)), 0.25),
        _float(goal.get("military", goal.get("military_weight", 0.25)), 0.25),
        _float(goal.get("tech", goal.get("tech_weight", 0.25)), 0.25),
        _float(goal.get("diplomacy", goal.get("diplomacy_weight", 0.25)), 0.25),
        foreign["max_threat"],
        foreign["mean_trust"],
        _float(fronts.get("max_threat", 0.0), 0.0),
        1.0 if flags.get("need_defense") else 0.0,
        1.0 if flags.get("need_diplomacy") else 0.0,
    ])
    return features


def proposal_features_from_record(record: Dict[str, Any],
                                  state_features: Sequence[float] | None = None
                                  ) -> List[float]:
    state = list(state_features) if state_features is not None else state_features_from_record(record)
    role = str(record.get("role") or "unknown")
    source = str(record.get("source") or "unknown")
    action = record.get("action") or {}
    action_name = str(action.get("action_name") or "")
    out = list(state)
    out.extend(_one_hot(role, ROLE_ORDER))
    out.extend(_one_hot(source, SOURCE_ORDER))
    out.extend([
        _float(record.get("score", 0.0), 0.0),
        _float(record.get("urgency", 0.0), 0.0),
        _bucket(action_name) / 4095.0,
    ])
    return out


class TracePolicyDataset:
    """Minimal dataset wrapper with optional torch tensor output."""

    def __init__(self,
                 records: Iterable[Dict[str, Any]] | None = None,
                 paths: Iterable[str | Path] | None = None,
                 tensor: bool = True):
        all_records: List[Dict[str, Any]] = []
        if records is not None:
            all_records.extend(records)
        for path in paths or []:
            all_records.extend(load_trace_jsonl(path))
        self.examples = records_to_examples(all_records)
        self.tensor = tensor

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        example = self.examples[idx]
        item: Dict[str, Any] = {
            "state_features": list(example.state_features),
            "proposal_features": list(example.proposal_features),
            "role_index": example.role_index,
            "source_index": example.source_index,
            "action_bucket": example.action_bucket,
            "record": example.record,
        }
        if self.tensor:
            try:
                import torch

                item["state_features"] = torch.tensor(
                    example.state_features, dtype=torch.float32)
                item["proposal_features"] = torch.tensor(
                    example.proposal_features, dtype=torch.float32)
                item["role_index"] = torch.tensor(example.role_index, dtype=torch.long)
                item["source_index"] = torch.tensor(example.source_index, dtype=torch.long)
                item["action_bucket"] = torch.tensor(example.action_bucket, dtype=torch.long)
            except Exception:
                pass
        return item


def _foreign_summary(relations: Dict[Any, Any]) -> Dict[str, float]:
    if not relations:
        return {"max_threat": 0.0, "mean_trust": 0.5}
    threats = []
    trusts = []
    for rel in relations.values():
        if not isinstance(rel, dict):
            continue
        threats.append(_float(rel.get("threat", 0.0), 0.0))
        trusts.append(_float(rel.get("trust", 0.5), 0.5))
    return {
        "max_threat": max(threats, default=0.0),
        "mean_trust": sum(trusts) / max(len(trusts), 1),
    }


def _one_hot(value: str, order: Sequence[str]) -> List[float]:
    idx = _index_or_unknown(value, order)
    return [1.0 if i == idx else 0.0 for i in range(len(order))]


def _index_or_unknown(value: str, order: Sequence[str]) -> int:
    if value in order:
        return order.index(value)
    return len(order) - 1


def _bucket(text: str, n_buckets: int = 4096) -> int:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % n_buckets


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _log1p(value: Any) -> float:
    import math

    return math.log1p(max(0.0, _float(value, 0.0)))
