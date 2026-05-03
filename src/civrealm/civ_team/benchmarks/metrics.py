"""Per-episode metrics for a CivTeam run."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from civrealm.civ_team.runtime.domain_model.state_summary import count_entities


@dataclass
class TeamMetrics:
    final_turn: int = 0
    steps: int = 0
    cumulative_reward: float = 0.0
    peak_cities: int = 0
    peak_units: int = 0
    enemy_units_seen_peak: int = 0
    role_action_counts: Dict[str, int] = field(default_factory=dict)
    source_action_counts: Dict[str, int] = field(default_factory=dict)
    fallback_counts: Dict[str, int] = field(default_factory=dict)
    government_counts: Dict[str, int] = field(default_factory=dict)
    strategist_replans: int = 0
    terminated: bool = False
    truncated: bool = False
    final_goals: Dict[str, Any] = field(default_factory=dict)

    def update_from_info(self, info: Dict[str, Any], observation: Any = None) -> None:
        self.final_turn = int(info.get("turn", self.final_turn))
        c = count_entities(info, observation, "city")
        u = count_entities(info, observation, "unit")
        eu = count_entities(info, observation, "others_unit")
        if c > self.peak_cities:
            self.peak_cities = c
        if u > self.peak_units:
            self.peak_units = u
        if eu > self.enemy_units_seen_peak:
            self.enemy_units_seen_peak = eu

    def note_team_snapshot(self, snap: Dict[str, Any]) -> None:
        for k, v in (snap.get("metrics") or {}).items():
            if k.startswith("role_action."):
                role = k.split(".", 1)[1]
                self.role_action_counts[role] = int(v)
            if k.startswith("source_action."):
                source = k.split(".", 1)[1]
                self.source_action_counts[source] = int(v)
            if k.startswith("fallback."):
                self.fallback_counts[k] = int(v)
            if k.startswith("government.") or k.startswith("delegation."):
                self.government_counts[k] = int(v)
        self.final_goals = snap.get("goals", {})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_turn": self.final_turn,
            "steps": self.steps,
            "cumulative_reward": self.cumulative_reward,
            "peak_cities": self.peak_cities,
            "peak_units": self.peak_units,
            "enemy_units_seen_peak": self.enemy_units_seen_peak,
            "role_action_counts": dict(self.role_action_counts),
            "source_action_counts": dict(self.source_action_counts),
            "fallback_counts": dict(self.fallback_counts),
            "government_counts": dict(self.government_counts),
            "terminated": self.terminated,
            "truncated": self.truncated,
            "final_goals": self.final_goals,
        }


def aggregate(metrics_list: List[TeamMetrics]) -> Dict[str, Any]:
    if not metrics_list:
        return {}
    n = len(metrics_list)
    def avg(key):
        return sum(getattr(m, key) for m in metrics_list) / n
    role_totals: Dict[str, int] = {}
    source_totals: Dict[str, int] = {}
    fallback_total = 0
    for m in metrics_list:
        for role, count in m.role_action_counts.items():
            role_totals[role] = role_totals.get(role, 0) + count
        for source, count in m.source_action_counts.items():
            source_totals[source] = source_totals.get(source, 0) + count
        fallback_total += sum(m.fallback_counts.values())
    total_actions = max(sum(source_totals.values()), 1)
    return {
        "episodes": n,
        "avg_final_turn": avg("final_turn"),
        "avg_steps": avg("steps"),
        "avg_reward": avg("cumulative_reward"),
        "avg_peak_cities": avg("peak_cities"),
        "avg_peak_units": avg("peak_units"),
        "fallback_per_action": fallback_total / total_actions,
        "role_action_share": {
            k: v / max(sum(role_totals.values()), 1) for k, v in role_totals.items()
        },
        "source_action_share": {
            k: v / total_actions for k, v in source_totals.items()
        },
    }
