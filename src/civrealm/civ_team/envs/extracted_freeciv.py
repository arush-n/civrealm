"""Offline Freeciv decision slices extracted from live traces.

These tiny envs do not simulate Freeciv physics. They replay real Freeciv
decision surfaces: controller type, actor id, legal action names, goals,
relations, advisor context, and the action that was chosen in a live run.

Use them for fast targeted validation before paying Docker/server cost.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from civrealm.civ_team.train.hierarchy import action_category


@dataclass(frozen=True)
class ExtractedDecisionSlice:
    turn: int
    role: str
    source: str
    ctrl_type: str
    actor_id: Any
    expected_action: str
    legal_actions: List[str]
    goal: Dict[str, Any]
    foreign_relations: Dict[str, Any]
    fronts: Dict[str, Any]
    city_plans: Dict[str, Any]
    strategic_flags: Dict[str, Any]
    subagent_reports: Dict[str, Any]
    category: str

    def action_tuple(self) -> Tuple[str, Any, str]:
        return self.ctrl_type, self.actor_id, self.expected_action

    def to_record(self) -> Dict[str, Any]:
        return asdict(self)


class ExtractedFreecivSliceEnv:
    """Gym-like env over extracted Freeciv action surfaces."""

    def __init__(self,
                 slices: Sequence[ExtractedDecisionSlice | Dict[str, Any]],
                 *,
                 strict: bool = True,
                 reward_expected: float = 1.0,
                 reward_legal: float = 0.2,
                 reward_illegal: float = -1.0):
        self.slices = [_coerce_slice(s) for s in slices]
        self.strict = strict
        self.reward_expected = reward_expected
        self.reward_legal = reward_legal
        self.reward_illegal = reward_illegal
        self.index = 0
        self.actions_seen: List[Tuple[str, Any, str]] = []
        self.illegal_actions: List[Any] = []

    def reset(self, **_kwargs):
        self.index = 0
        self.actions_seen = []
        self.illegal_actions = []
        if not self.slices:
            return {}, _empty_info()
        return self._obs_info(self.slices[0])

    def step(self, action):
        if self.index >= len(self.slices):
            return {}, 0.0, True, False, _empty_info()
        current = self.slices[self.index]
        legal = set(current.legal_actions)
        reward = 0.0
        if action is None:
            reward = self.reward_illegal
            self.illegal_actions.append(action)
            if self.strict:
                raise AssertionError("ExtractedFreecivSliceEnv received None action")
        else:
            ctrl_type, actor_id, action_name = action
            valid_actor = (
                ctrl_type == current.ctrl_type and _same_actor(actor_id, current.actor_id)
            )
            valid_action = valid_actor and action_name in legal
            if not valid_action:
                reward = self.reward_illegal
                self.illegal_actions.append(action)
                if self.strict:
                    raise AssertionError(
                        f"illegal extracted action {action!r}; expected "
                        f"{current.ctrl_type}:{current.actor_id} in {sorted(legal)!r}"
                    )
            else:
                self.actions_seen.append((ctrl_type, actor_id, action_name))
                reward = (
                    self.reward_expected
                    if action_name == current.expected_action
                    else self.reward_legal
                )
        self.index += 1
        terminated = self.index >= len(self.slices)
        if terminated:
            return {}, reward, True, False, _empty_info()
        obs, info = self._obs_info(self.slices[self.index])
        return obs, reward, False, False, info

    def close(self):
        pass

    def _obs_info(self, item: ExtractedDecisionSlice):
        obs = _observation_for_slice(item)
        info = {
            "turn": item.turn,
            "my_player_id": 0,
            "available_actions": {
                item.ctrl_type: {
                    item.actor_id: {name: True for name in item.legal_actions}
                }
            },
            "extracted_freeciv": {
                "role": item.role,
                "source": item.source,
                "category": item.category,
                "expected_action": list(item.action_tuple()),
            },
        }
        return obs, info


def extract_slices_from_trace_records(
    records: Iterable[Dict[str, Any]],
    *,
    ctrl_types: Optional[Iterable[str]] = None,
    roles: Optional[Iterable[str]] = None,
    categories: Optional[Iterable[str]] = None,
    per_category: Optional[int] = None,
    max_slices: Optional[int] = None,
) -> List[ExtractedDecisionSlice]:
    ctrl_filter = set(ctrl_types or [])
    role_filter = set(roles or [])
    category_filter = set(categories or [])
    category_counts: Dict[str, int] = {}
    out: List[ExtractedDecisionSlice] = []
    for record in records:
        if record.get("type") != "action":
            continue
        action = record.get("action") or {}
        ctrl_type = str(action.get("ctrl_type") or "")
        role = str(record.get("role") or "unknown")
        action_name = str(action.get("action_name") or "")
        category = action_category(ctrl_type, action_name)
        if ctrl_filter and ctrl_type not in ctrl_filter:
            continue
        if role_filter and role not in role_filter:
            continue
        if category_filter and category not in category_filter:
            continue
        if per_category is not None and category_counts.get(category, 0) >= per_category:
            continue
        legal = [str(x) for x in record.get("legal_actions") or []]
        if not ctrl_type or not action_name or action_name not in legal:
            continue
        out.append(ExtractedDecisionSlice(
            turn=int(record.get("turn", 0) or 0),
            role=role,
            source=str(record.get("source") or "unknown"),
            ctrl_type=ctrl_type,
            actor_id=action.get("actor_id"),
            expected_action=action_name,
            legal_actions=legal,
            goal=dict(record.get("goal") or {}),
            foreign_relations=dict(record.get("foreign_relations") or {}),
            fronts=dict(record.get("fronts") or {}),
            city_plans=dict(record.get("city_plans") or {}),
            strategic_flags=dict(record.get("strategic_flags") or {}),
            subagent_reports=dict(record.get("subagent_reports") or {}),
            category=category,
        ))
        category_counts[category] = category_counts.get(category, 0) + 1
        if max_slices is not None and len(out) >= max_slices:
            break
    return out


def extract_slices_from_trace_file(path: str | Path, **kwargs) -> List[ExtractedDecisionSlice]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    return extract_slices_from_trace_records(records, **kwargs)


def save_slices(path: str | Path, slices: Sequence[ExtractedDecisionSlice]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "civteam.extracted_freeciv_slices.v1",
        "slices": [item.to_record() for item in slices],
    }
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def load_slices(path: str | Path) -> List[ExtractedDecisionSlice]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("slices", data if isinstance(data, list) else [])
    return [_coerce_slice(row) for row in rows]


def make_extracted_env(path: str | Path, **kwargs) -> ExtractedFreecivSliceEnv:
    return ExtractedFreecivSliceEnv(load_slices(path), **kwargs)


def _observation_for_slice(item: ExtractedDecisionSlice) -> Dict[str, Any]:
    obs: Dict[str, Any] = {
        "player": {0: {"player_id": 0, "government_name": "Despotism"}},
        "unit": {},
        "city": {},
        "others_player": {},
        "others_unit": {},
        "others_city": {},
        "dipl": {},
    }
    for key, rel in (item.foreign_relations or {}).items():
        if not isinstance(rel, dict):
            continue
        player_id = _safe_int(rel.get("player_id", key), key)
        obs["others_player"][player_id] = {
            "player_id": player_id,
            "score": rel.get("score", -1),
            "is_alive": rel.get("is_alive", True),
            "diplomatic_state": rel.get("diplomatic_state", "No contact"),
            "love": rel.get("love", 0),
        }
        obs["dipl"][player_id] = {
            "diplomatic_state": rel.get("diplomatic_state", "No contact")
        }
    if item.ctrl_type == "unit":
        obs["unit"][item.actor_id] = {
            "owner": 0,
            "type_rule_name": _infer_unit_type(item),
        }
    elif item.ctrl_type == "city":
        obs["city"][item.actor_id] = {
            "owner": 0,
            "size": _city_size(item),
        }
    return obs


def _infer_unit_type(item: ExtractedDecisionSlice) -> str:
    text = " ".join([item.expected_action] + item.legal_actions).lower()
    if "build city" in text or "settler" in text:
        return "Settlers"
    if any(word in text for word in ("road", "mine", "irrigation", "cultivate", "plant")):
        return "Workers"
    if item.role == "military" or any(word in text for word in ("fortify", "attack")):
        return "Warriors"
    return "Workers"


def _city_size(item: ExtractedDecisionSlice) -> float:
    plan = (item.city_plans or {}).get(str(item.actor_id)) or {}
    try:
        return float(plan.get("size", 1.0))
    except (TypeError, ValueError):
        return 1.0


def _coerce_slice(value: ExtractedDecisionSlice | Dict[str, Any]) -> ExtractedDecisionSlice:
    if isinstance(value, ExtractedDecisionSlice):
        return value
    return ExtractedDecisionSlice(**value)


def _empty_info() -> Dict[str, Any]:
    return {"turn": 0, "my_player_id": 0, "available_actions": {}}


def _same_actor(left: Any, right: Any) -> bool:
    try:
        return int(left) == int(right)
    except (TypeError, ValueError):
        return str(left) == str(right)


def _safe_int(value: Any, default: Any) -> Any:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctrl-type", action="append", default=[])
    ap.add_argument("--role", action="append", default=[])
    ap.add_argument("--category", action="append", default=[])
    ap.add_argument("--per-category", type=int, default=None)
    ap.add_argument("--max-slices", type=int, default=None)
    args = ap.parse_args()
    slices = extract_slices_from_trace_file(
        args.trace,
        ctrl_types=args.ctrl_type,
        roles=args.role,
        categories=args.category,
        per_category=args.per_category,
        max_slices=args.max_slices,
    )
    save_slices(args.out, slices)
    print(json.dumps({
        "out": args.out,
        "slices": len(slices),
        "ctrl_types": sorted({s.ctrl_type for s in slices}),
        "roles": sorted({s.role for s in slices}),
        "categories": sorted({s.category for s in slices}),
    }, indent=2))


if __name__ == "__main__":
    main()
