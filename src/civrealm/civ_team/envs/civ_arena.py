"""Tiny multi-civilization arenas for agent-civ interaction tests.

These envs are intentionally smaller than Freeciv. They preserve the strategic
interfaces we care about: every civ has role-factored actions, simultaneous
opponents, diplomacy/combat/economy/research state, and deterministic rewards.
Use them for fast self-play, communication, and curriculum checks before paying
the cost of a live Freeciv server.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import gymnasium as gym
from gymnasium import spaces


ROLE_ORDER = (
    "strategist",
    "diplomat",
    "military",
    "engineer",
    "governor",
    "science",
    "economy",
)

ROLE_AGENT_TYPES: Dict[str, str] = {
    "strategist": "llm",
    "diplomat": "llm",
    "military": "tensor",
    "engineer": "tensor",
    "governor": "tensor",
    "science": "llm",
    "economy": "tensor",
}

STRATEGY_STYLES = ("balanced", "expansion", "military", "science", "diplomacy")


@dataclass(frozen=True)
class ArenaAction:
    """High-level action emitted by one role in a small arena turn."""

    role: str
    kind: str
    target_civ: Optional[int] = None
    value: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    source: str = "scripted"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ArenaCivState:
    """Compact civ state for deterministic arena dynamics."""

    civ_id: int
    name: str
    cities: int = 1
    population: float = 2.0
    workers: int = 1
    settlers: int = 1
    military: float = 1.0
    science: float = 0.0
    gold: float = 8.0
    production: float = 0.0
    techs: Tuple[str, ...] = ()
    strategy: Dict[str, float] = field(default_factory=lambda: {
        "expansion": 0.25,
        "military": 0.25,
        "tech": 0.25,
        "diplomacy": 0.25,
    })

    def score(self, relations: Mapping[int, float]) -> float:
        relation_bonus = sum(relations.values()) / max(len(relations), 1)
        return (
            4.0 * self.cities
            + 1.5 * self.population
            + 1.2 * self.military
            + 2.0 * len(self.techs)
            + 0.03 * self.gold
            + 0.5 * relation_bonus
        )

    def public_view(self) -> Dict[str, Any]:
        return {
            "civ_id": self.civ_id,
            "name": self.name,
            "cities": self.cities,
            "population": round(self.population, 3),
            "military": round(self.military, 3),
            "tech_count": len(self.techs),
            "gold_bucket": int(self.gold // 10),
        }


@dataclass
class ArenaScenario:
    """Scenario definition for a small civ-vs-civ arena."""

    scenario_id: str
    civs: List[ArenaCivState]
    max_turns: int = 30
    map_city_slots: int = 10
    description: str = ""


class ScriptedArenaCivAgent:
    """Deterministic full-civ policy covering every major game role."""

    def __init__(self, style: str = "balanced", source: str = "scripted"):
        if style not in STRATEGY_STYLES:
            raise ValueError(f"unknown arena style {style!r}")
        self.style = style
        self.source = source

    def act(self, observation: Mapping[str, Any]) -> List[ArenaAction]:
        own = observation["self"]
        opponents = list((observation.get("opponents") or {}).values())
        target = _best_target(opponents)
        weights = _style_weights(self.style, own, target)
        actions = [
            ArenaAction("strategist", "set_goal", target_civ=target, params=weights, source=self.source),
            _diplomat_action(weights, target, observation, self.source),
            _military_action(weights, target, own, observation, self.source),
            _engineer_action(own, self.source),
            _governor_action(weights, own, observation, self.source),
            _science_action(weights, own, self.source),
            _economy_action(weights, self.source),
        ]
        return actions


class MultiCivArenaEnv(gym.Env):
    """Simultaneous Markov-game env where whole agent civs interact."""

    metadata = {"render_modes": []}

    def __init__(self, scenario: ArenaScenario):
        super().__init__()
        self.initial_scenario = deepcopy(scenario)
        self.action_space = spaces.Dict({
            str(c.civ_id): spaces.Sequence(spaces.Dict({}))
            for c in scenario.civs
        })
        self.observation_space = spaces.Dict({})
        self.turn = 0
        self.civs: Dict[int, ArenaCivState] = {}
        self.relations: Dict[Tuple[int, int], float] = {}
        self.ledger: List[Dict[str, Any]] = []
        self._last_scores: Dict[int, float] = {}
        self.reset()

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        scenario = deepcopy(self.initial_scenario)
        self.turn = 0
        self.civs = {c.civ_id: c for c in scenario.civs}
        self.relations = {}
        ids = sorted(self.civs)
        for i in ids:
            for j in ids:
                if i < j:
                    self.relations[(i, j)] = 0.0
        self.ledger = []
        self._last_scores = {
            cid: civ.score(self._relations_for(cid))
            for cid, civ in self.civs.items()
        }
        return self._observations(), self._info({})

    def step(self, actions_by_civ: Mapping[int, Sequence[ArenaAction | Mapping[str, Any]]]):
        normalized = {
            int(cid): _coerce_actions(actions)
            for cid, actions in actions_by_civ.items()
            if int(cid) in self.civs
        }
        role_coverage = {
            cid: sorted({a.role for a in actions})
            for cid, actions in normalized.items()
        }
        before_scores = dict(self._last_scores)
        events: List[Dict[str, Any]] = []

        self.turn += 1
        self._base_growth(events)
        self._apply_role_actions(normalized, events)

        rewards: Dict[int, float] = {}
        for cid, civ in self.civs.items():
            new_score = civ.score(self._relations_for(cid))
            rewards[cid] = new_score - before_scores.get(cid, new_score)
            self._last_scores[cid] = new_score

        terminated = self.turn >= self.initial_scenario.max_turns or self._one_civ_left()
        info = self._info({
            "events": events,
            "role_coverage": role_coverage,
            "scores": dict(self._last_scores),
        })
        self.ledger.append({
            "turn": self.turn,
            "actions": {
                str(cid): [a.to_dict() for a in actions]
                for cid, actions in normalized.items()
            },
            "events": events,
            "rewards": rewards,
            "scores": dict(self._last_scores),
        })
        return self._observations(), rewards, terminated, False, info

    def rollout(self,
                agents: Mapping[int, ScriptedArenaCivAgent],
                *,
                max_turns: Optional[int] = None) -> List[Dict[str, Any]]:
        observations, _info = self.reset()
        limit = max_turns or self.initial_scenario.max_turns
        for _ in range(limit):
            actions = {
                cid: agent.act(observations[cid])
                for cid, agent in agents.items()
            }
            observations, _rewards, terminated, _truncated, _info = self.step(actions)
            if terminated:
                break
        return list(self.ledger)

    def legal_action_templates(self, civ_id: int, role: str) -> List[ArenaAction]:
        own = self._observation_for(civ_id)["self"]
        target = _best_target(list(self._observation_for(civ_id)["opponents"].values()))
        catalog = _role_action_catalog(own, target)
        return [ArenaAction(role=role, **row) for row in catalog.get(role, [])]

    def _apply_role_actions(self,
                            actions_by_civ: Mapping[int, Sequence[ArenaAction]],
                            events: List[Dict[str, Any]]) -> None:
        for role in ROLE_ORDER:
            role_actions = {
                cid: next((a for a in actions if a.role == role), None)
                for cid, actions in actions_by_civ.items()
            }
            if role == "strategist":
                self._resolve_strategy(role_actions, events)
            elif role == "economy":
                self._resolve_economy(role_actions, events)
            elif role == "diplomat":
                self._resolve_diplomacy(role_actions, events)
            elif role == "science":
                self._resolve_science(role_actions, events)
            elif role == "governor":
                self._resolve_governor(role_actions, events)
            elif role == "engineer":
                self._resolve_engineer(role_actions, events)
            elif role == "military":
                self._resolve_military(role_actions, events)

    def _resolve_strategy(self, actions: Mapping[int, Optional[ArenaAction]], events: List[Dict[str, Any]]) -> None:
        for cid, action in actions.items():
            if action and action.kind == "set_goal":
                self.civs[cid].strategy = _normalized_weights(action.params)
                events.append(_event("strategy", cid, action.kind, action.params))

    def _resolve_economy(self, actions: Mapping[int, Optional[ArenaAction]], events: List[Dict[str, Any]]) -> None:
        for cid, action in actions.items():
            if not action:
                continue
            civ = self.civs[cid]
            if action.kind == "science_budget":
                civ.science += 0.8
                civ.gold -= 0.2
            elif action.kind == "tax_budget":
                civ.gold += 1.0
            elif action.kind == "war_budget":
                civ.military += 0.25
                civ.gold -= 0.4
            events.append(_event("economy", cid, action.kind))

    def _resolve_diplomacy(self, actions: Mapping[int, Optional[ArenaAction]], events: List[Dict[str, Any]]) -> None:
        for cid, action in actions.items():
            if not action or action.target_civ is None or action.target_civ not in self.civs:
                continue
            delta = {
                "trade": 0.12,
                "offer_peace": 0.08,
                "share_maps": 0.05,
                "denounce": -0.12,
                "demand_tribute": -0.18,
            }.get(action.kind, 0.0)
            self._shift_relation(cid, action.target_civ, delta)
            if action.kind == "trade" and self._relation(cid, action.target_civ) >= 0.0:
                self.civs[cid].gold += 0.8
                self.civs[action.target_civ].gold += 0.4
            events.append(_event("diplomacy", cid, action.kind, {"target": action.target_civ}))

    def _resolve_science(self, actions: Mapping[int, Optional[ArenaAction]], events: List[Dict[str, Any]]) -> None:
        for cid, action in actions.items():
            if not action:
                continue
            civ = self.civs[cid]
            focus = action.value or "Pottery"
            civ.science += 1.0 + 0.25 * civ.cities
            if civ.science >= _tech_cost(focus) and focus not in civ.techs:
                civ.techs = tuple(list(civ.techs) + [focus])
                civ.science = 0.0
                events.append(_event("science", cid, "researched", {"tech": focus}))
            else:
                events.append(_event("science", cid, "research_progress", {"tech": focus}))

    def _resolve_governor(self, actions: Mapping[int, Optional[ArenaAction]], events: List[Dict[str, Any]]) -> None:
        for cid, action in actions.items():
            if not action:
                continue
            civ = self.civs[cid]
            if action.kind == "build_settler" and civ.population >= 2:
                civ.settlers += 1
                civ.population -= 0.3
            elif action.kind == "build_unit":
                civ.military += 0.45
            elif action.kind == "build_library":
                civ.science += 1.1
            elif action.kind == "build_market":
                civ.gold += 1.5
            else:
                civ.population += 0.25
            events.append(_event("governor", cid, action.kind))

    def _resolve_engineer(self, actions: Mapping[int, Optional[ArenaAction]], events: List[Dict[str, Any]]) -> None:
        used_slots = sum(c.cities for c in self.civs.values())
        for cid, action in actions.items():
            if not action:
                continue
            civ = self.civs[cid]
            if action.kind == "settle_city" and civ.settlers > 0 and used_slots < self.initial_scenario.map_city_slots:
                civ.cities += 1
                civ.population += 1.0
                civ.settlers -= 1
                used_slots += 1
            elif action.kind == "improve_land":
                civ.production += 1.0
                civ.gold += 0.5
            elif action.kind == "road_network":
                civ.gold += 0.8
                civ.military += 0.1
            events.append(_event("engineer", cid, action.kind))

    def _resolve_military(self, actions: Mapping[int, Optional[ArenaAction]], events: List[Dict[str, Any]]) -> None:
        defenses = {
            cid for cid, action in actions.items()
            if action and action.kind in {"defend", "fortify_border"}
        }
        for cid, action in actions.items():
            if not action or action.target_civ is None or action.target_civ not in self.civs:
                continue
            attacker = self.civs[cid]
            defender = self.civs[action.target_civ]
            if action.kind in {"raid", "attack"}:
                attack = attacker.military * (1.15 if "Bronze Working" in attacker.techs else 1.0)
                defense = defender.military * (1.25 if action.target_civ in defenses else 1.0)
                margin = attack - defense
                self._shift_relation(cid, action.target_civ, -0.25)
                if margin > 0.35:
                    defender.military = max(0.0, defender.military - 0.55)
                    defender.gold = max(0.0, defender.gold - 1.0)
                    attacker.gold += 0.6
                    if action.kind == "attack" and defender.cities > 1 and margin > 1.2:
                        defender.cities -= 1
                        attacker.cities += 1
                    outcome = "success"
                else:
                    attacker.military = max(0.0, attacker.military - 0.35)
                    outcome = "repelled"
                events.append(_event("military", cid, action.kind, {
                    "target": action.target_civ,
                    "outcome": outcome,
                    "margin": round(margin, 3),
                }))
            elif action.kind in {"defend", "fortify_border"}:
                attacker.military += 0.05
                events.append(_event("military", cid, action.kind))

    def _base_growth(self, events: List[Dict[str, Any]]) -> None:
        for civ in self.civs.values():
            civ.population += 0.05 * civ.cities
            civ.gold += 0.2 * civ.cities + 0.05 * civ.population
            civ.production += 0.3 * civ.cities + 0.1 * civ.workers
            if civ.production >= 3.0:
                civ.production -= 3.0
                civ.population += 0.2
                events.append(_event("growth", civ.civ_id, "production_to_population"))

    def _one_civ_left(self) -> bool:
        alive = [c for c in self.civs.values() if c.cities > 0 and c.population > 0]
        return len(alive) <= 1

    def _observations(self) -> Dict[int, Dict[str, Any]]:
        return {cid: self._observation_for(cid) for cid in self.civs}

    def _observation_for(self, civ_id: int) -> Dict[str, Any]:
        own = self.civs[civ_id]
        opponents = {
            oid: {
                **other.public_view(),
                "relation": round(self._relation(civ_id, oid), 3),
            }
            for oid, other in self.civs.items()
            if oid != civ_id
        }
        return {
            "turn": self.turn,
            "self": {
                **own.public_view(),
                "workers": own.workers,
                "settlers": own.settlers,
                "science": round(own.science, 3),
                "gold": round(own.gold, 3),
                "production": round(own.production, 3),
                "techs": list(own.techs),
                "strategy": dict(own.strategy),
            },
            "opponents": opponents,
            "role_agent_types": dict(ROLE_AGENT_TYPES),
        }

    def _relations_for(self, civ_id: int) -> Dict[int, float]:
        return {
            oid: self._relation(civ_id, oid)
            for oid in self.civs
            if oid != civ_id
        }

    def _relation(self, a: int, b: int) -> float:
        key = (min(a, b), max(a, b))
        return self.relations.get(key, 0.0)

    def _shift_relation(self, a: int, b: int, delta: float) -> None:
        key = (min(a, b), max(a, b))
        self.relations[key] = max(-1.0, min(1.0, self.relations.get(key, 0.0) + delta))

    def _info(self, extra: Dict[str, Any]) -> Dict[str, Any]:
        info = {
            "turn": self.turn,
            "scenario_id": self.initial_scenario.scenario_id,
            "relations": {f"{a}:{b}": v for (a, b), v in self.relations.items()},
            "role_agent_types": dict(ROLE_AGENT_TYPES),
        }
        info.update(extra)
        return info


def make_arena_scenario(scenario_id: str = "balanced_duel", *, max_turns: int = 30) -> ArenaScenario:
    """Create a deterministic set-piece for agent-civ vs agent-civ tests."""

    if scenario_id == "settler_race":
        civs = [
            ArenaCivState(0, "Ada", cities=1, settlers=2, workers=1, military=0.8),
            ArenaCivState(1, "Babbage", cities=1, settlers=2, workers=1, military=0.8),
        ]
        return ArenaScenario(scenario_id, civs, max_turns=max_turns, map_city_slots=7,
                             description="Both civs race to settle scarce city slots.")
    if scenario_id == "border_war":
        civs = [
            ArenaCivState(0, "Ada", cities=2, settlers=0, military=2.2, gold=6),
            ArenaCivState(1, "Babbage", cities=2, settlers=0, military=2.0, gold=6),
        ]
        return ArenaScenario(scenario_id, civs, max_turns=max_turns, map_city_slots=5,
                             description="Two armed civs contest a tense border.")
    civs = [
        ArenaCivState(0, "Ada", cities=1, settlers=1, workers=1, military=1.0),
        ArenaCivState(1, "Babbage", cities=1, settlers=1, workers=1, military=1.0),
    ]
    return ArenaScenario(scenario_id, civs, max_turns=max_turns, map_city_slots=8,
                         description="Balanced two-civ interaction arena.")


def scenario_to_dict(scenario: ArenaScenario) -> Dict[str, Any]:
    return {
        "scenario_id": scenario.scenario_id,
        "max_turns": scenario.max_turns,
        "map_city_slots": scenario.map_city_slots,
        "description": scenario.description,
        "civs": [asdict(c) for c in scenario.civs],
    }


def scenario_from_dict(data: Mapping[str, Any]) -> ArenaScenario:
    civs = []
    for row in data.get("civs", []):
        item = dict(row)
        item["techs"] = tuple(item.get("techs") or ())
        civs.append(ArenaCivState(**item))
    return ArenaScenario(
        scenario_id=str(data.get("scenario_id", "custom_arena")),
        civs=civs,
        max_turns=int(data.get("max_turns", 30)),
        map_city_slots=int(data.get("map_city_slots", 10)),
        description=str(data.get("description", "")),
    )


def _coerce_actions(actions: Sequence[ArenaAction | Mapping[str, Any]]) -> List[ArenaAction]:
    out = []
    seen_roles = set()
    for action in actions:
        item = action if isinstance(action, ArenaAction) else ArenaAction(**dict(action))
        if item.role not in ROLE_ORDER or item.role in seen_roles:
            continue
        out.append(item)
        seen_roles.add(item.role)
    return out


def _role_action_catalog(own: Mapping[str, Any], target: Optional[int]) -> Dict[str, List[Dict[str, Any]]]:
    return {
        "strategist": [
            {"kind": "set_goal", "target_civ": target, "params": _style_weights(style, own, target)}
            for style in STRATEGY_STYLES
        ],
        "diplomat": [
            {"kind": "trade", "target_civ": target},
            {"kind": "offer_peace", "target_civ": target},
            {"kind": "denounce", "target_civ": target},
            {"kind": "demand_tribute", "target_civ": target},
        ],
        "military": [
            {"kind": "defend", "target_civ": target},
            {"kind": "fortify_border", "target_civ": target},
            {"kind": "raid", "target_civ": target},
            {"kind": "attack", "target_civ": target},
        ],
        "engineer": [
            {"kind": "settle_city"},
            {"kind": "improve_land"},
            {"kind": "road_network"},
        ],
        "governor": [
            {"kind": "build_settler"},
            {"kind": "build_unit"},
            {"kind": "build_library"},
            {"kind": "build_market"},
            {"kind": "grow_city"},
        ],
        "science": [
            {"kind": "research", "value": "Pottery"},
            {"kind": "research", "value": "Bronze Working"},
            {"kind": "research", "value": "Writing"},
            {"kind": "research", "value": "Currency"},
        ],
        "economy": [
            {"kind": "tax_budget"},
            {"kind": "science_budget"},
            {"kind": "war_budget"},
        ],
    }


def _best_target(opponents: Sequence[Mapping[str, Any]]) -> Optional[int]:
    if not opponents:
        return None
    ranked = sorted(opponents, key=lambda x: (float(x.get("military", 0)), float(x.get("cities", 0))), reverse=True)
    return int(ranked[0]["civ_id"])


def _style_weights(style: str, own: Mapping[str, Any], target: Optional[int]) -> Dict[str, float]:
    weights = {
        "balanced": {"expansion": 0.25, "military": 0.25, "tech": 0.25, "diplomacy": 0.25},
        "expansion": {"expansion": 0.55, "military": 0.15, "tech": 0.15, "diplomacy": 0.15},
        "military": {"expansion": 0.10, "military": 0.60, "tech": 0.15, "diplomacy": 0.15},
        "science": {"expansion": 0.15, "military": 0.10, "tech": 0.60, "diplomacy": 0.15},
        "diplomacy": {"expansion": 0.15, "military": 0.10, "tech": 0.20, "diplomacy": 0.55},
    }[style]
    if target is None:
        weights["diplomacy"] *= 0.5
    if int(own.get("settlers", 0)) <= 0:
        weights["expansion"] *= 0.8
    return _normalized_weights(weights)


def _normalized_weights(weights: Mapping[str, Any]) -> Dict[str, float]:
    raw = {
        name: max(0.0, float(weights.get(name, 0.0)))
        for name in ("expansion", "military", "tech", "diplomacy")
    }
    total = sum(raw.values()) or 1.0
    return {name: value / total for name, value in raw.items()}


def _diplomat_action(weights: Mapping[str, float], target: Optional[int],
                     observation: Mapping[str, Any], source: str) -> ArenaAction:
    relation = 0.0
    if target is not None:
        relation = float((observation.get("opponents") or {}).get(target, {}).get("relation", 0.0))
    if weights["diplomacy"] >= 0.35 and relation >= -0.3:
        kind = "trade"
    elif weights["military"] >= 0.45:
        kind = "denounce"
    else:
        kind = "offer_peace"
    return ArenaAction("diplomat", kind, target_civ=target, source=source)


def _military_action(weights: Mapping[str, float], target: Optional[int],
                     own: Mapping[str, Any], observation: Mapping[str, Any],
                     source: str) -> ArenaAction:
    relation = 0.0
    if target is not None:
        relation = float((observation.get("opponents") or {}).get(target, {}).get("relation", 0.0))
    if weights["military"] >= 0.50 and relation < 0.15 and float(own.get("military", 0)) >= 1.4:
        return ArenaAction("military", "attack", target_civ=target, source=source)
    if weights["military"] >= 0.35:
        return ArenaAction("military", "fortify_border", target_civ=target, source=source)
    return ArenaAction("military", "defend", target_civ=target, source=source)


def _engineer_action(own: Mapping[str, Any], source: str) -> ArenaAction:
    if int(own.get("settlers", 0)) > 0:
        return ArenaAction("engineer", "settle_city", source=source)
    if float(own.get("gold", 0.0)) < 8.0:
        return ArenaAction("engineer", "road_network", source=source)
    return ArenaAction("engineer", "improve_land", source=source)


def _governor_action(weights: Mapping[str, float], own: Mapping[str, Any],
                     observation: Mapping[str, Any], source: str) -> ArenaAction:
    if weights["military"] >= 0.40:
        return ArenaAction("governor", "build_unit", source=source)
    if weights["tech"] >= 0.40:
        return ArenaAction("governor", "build_library", source=source)
    if weights["expansion"] >= 0.35 and float(own.get("population", 0)) >= 2:
        return ArenaAction("governor", "build_settler", source=source)
    if weights["diplomacy"] >= 0.35:
        return ArenaAction("governor", "build_market", source=source)
    return ArenaAction("governor", "grow_city", source=source)


def _science_action(weights: Mapping[str, float], own: Mapping[str, Any], source: str) -> ArenaAction:
    techs = set(own.get("techs") or [])
    if weights["military"] >= 0.35 and "Bronze Working" not in techs:
        tech = "Bronze Working"
    elif weights["tech"] >= 0.35 and "Writing" not in techs:
        tech = "Writing"
    elif weights["diplomacy"] >= 0.30 and "Currency" not in techs:
        tech = "Currency"
    else:
        tech = "Pottery"
    return ArenaAction("science", "research", value=tech, source=source)


def _economy_action(weights: Mapping[str, float], source: str) -> ArenaAction:
    if weights["military"] >= 0.40:
        kind = "war_budget"
    elif weights["tech"] >= 0.35:
        kind = "science_budget"
    else:
        kind = "tax_budget"
    return ArenaAction("economy", kind, source=source)


def _tech_cost(tech: str) -> float:
    return {
        "Pottery": 2.0,
        "Bronze Working": 2.5,
        "Writing": 3.0,
        "Currency": 3.5,
    }.get(tech, 3.0)


def _event(kind: str, civ_id: int, action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {"kind": kind, "civ_id": civ_id, "action": action, **(payload or {})}
