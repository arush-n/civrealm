"""Per-episode metrics for a CivTeam run.

Tracks reward, survival, objective completion, military exchanges, tech
progress, and per-role contribution. Supports held-out scenario buckets via
fixed seeds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from civrealm.civ_team.state_summary import count_entities


@dataclass
class TeamMetrics:
    # Identification
    scenario: str = ""
    seed: Optional[int] = None
    bucket: str = "train"  # "train" | "val" | "test"

    # Lifecycle
    final_turn: int = 0
    steps: int = 0
    terminated: bool = False
    truncated: bool = False
    survived: bool = True               # last city not lost
    won: bool = False                   # objective completed / score positive
    objective_completed: bool = False   # minigame done_fn fired with success

    # Reward
    cumulative_reward: float = 0.0
    final_reward: float = 0.0

    # State peaks / deltas
    peak_cities: int = 0
    peak_units: int = 0
    enemy_units_seen_peak: int = 0
    final_cities: int = 0
    final_units: int = 0

    # Score / tech / military exchanges
    initial_score: float = 0.0
    final_score: float = 0.0
    initial_techs: int = 0
    final_techs: int = 0
    enemy_units_killed: int = 0
    own_units_lost: int = 0
    cities_captured: int = 0
    cities_lost: int = 0

    # Per-role contribution
    role_action_counts: Dict[str, int] = field(default_factory=dict)
    strategist_replans: int = 0
    final_goals: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def update_from_info(self, info: Dict[str, Any], observation: Any = None,
                          reward: float = 0.0) -> None:
        self.final_turn = int(info.get("turn", self.final_turn))
        c = count_entities(info, observation, "city")
        u = count_entities(info, observation, "unit")
        eu = count_entities(info, observation, "others_unit")
        self.final_cities = c
        self.final_units = u
        if c > self.peak_cities:
            self.peak_cities = c
        if u > self.peak_units:
            self.peak_units = u
        if eu > self.enemy_units_seen_peak:
            self.enemy_units_seen_peak = eu

        # Score / tech (best-effort; depends on env exposure).
        llm = (info or {}).get("llm_info") or {}
        player = llm.get("player") or {}
        score = player.get("score")
        if isinstance(score, (int, float)):
            self.final_score = float(score)
            if self.initial_score == 0.0:
                self.initial_score = float(score)
        techs = llm.get("tech") or {}
        known = techs.get("known") or techs.get("researched") or []
        if hasattr(known, "__len__"):
            self.final_techs = len(known)
            if self.initial_techs == 0:
                self.initial_techs = len(known)

        mt = info.get("minitask") or {}
        # Real schema: success in {1,0,-1}, status enum, task-specific metrics.
        # The exchange-counter keys below only exist on some battle scenarios.
        self.enemy_units_killed = int(mt.get("enemy_units_killed",
                                              self.enemy_units_killed) or 0)
        self.own_units_lost = int(mt.get("own_units_lost",
                                          self.own_units_lost) or 0)
        self.cities_captured = int(mt.get("cities_captured",
                                           self.cities_captured) or 0)
        self.cities_lost = int(mt.get("cities_lost", self.cities_lost) or 0)
        # `success` is the canonical objective signal on every minitask.
        success_raw = mt.get("success", -1)
        if success_raw == 1 or success_raw is True:
            self.objective_completed = True
        elif success_raw == 0 or success_raw is False:
            self.objective_completed = False

        self.final_reward = float(reward)

    def note_team_snapshot(self, snap: Dict[str, Any]) -> None:
        for k, v in (snap.get("metrics") or {}).items():
            if k.startswith("role_action."):
                self.role_action_counts[k.split(".", 1)[1]] = int(v)
        self.final_goals = snap.get("goals", {})

    def finalize(self, terminated: bool, truncated: bool,
                  objective_completed: Optional[bool] = None) -> None:
        self.terminated = terminated
        self.truncated = truncated
        # If the caller passes an explicit signal, honor it; otherwise keep
        # whatever was set during update_from_info().
        if objective_completed is not None:
            self.objective_completed = bool(objective_completed)
        self.survived = self.final_cities > 0
        self.won = (self.objective_completed
                     or (self.final_score > self.initial_score
                          and self.cumulative_reward > 0))

    def score_delta(self) -> float:
        return self.final_score - self.initial_score

    def tech_progress(self) -> int:
        return max(0, self.final_techs - self.initial_techs)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario, "seed": self.seed, "bucket": self.bucket,
            "final_turn": self.final_turn, "steps": self.steps,
            "terminated": self.terminated, "truncated": self.truncated,
            "survived": self.survived, "won": self.won,
            "objective_completed": self.objective_completed,
            "cumulative_reward": self.cumulative_reward,
            "final_reward": self.final_reward,
            "peak_cities": self.peak_cities, "peak_units": self.peak_units,
            "enemy_units_seen_peak": self.enemy_units_seen_peak,
            "final_cities": self.final_cities, "final_units": self.final_units,
            "score_delta": self.score_delta(),
            "tech_progress": self.tech_progress(),
            "enemy_units_killed": self.enemy_units_killed,
            "own_units_lost": self.own_units_lost,
            "cities_captured": self.cities_captured,
            "cities_lost": self.cities_lost,
            "role_action_counts": dict(self.role_action_counts),
            "final_goals": self.final_goals,
        }


# --- Held-out seed buckets -------------------------------------------------

# Fixed seeds so train/val/test results are reproducible. Don't change after
# benchmarking has started; that invalidates historical comparisons.
SEED_BUCKETS: Dict[str, Tuple[int, ...]] = {
    "train": (101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
              111, 112, 113, 114, 115, 116),
    "val":   (201, 202, 203, 204),
    "test":  (301, 302, 303, 304, 305, 306, 307, 308),
}


def seeds_for(bucket: str) -> Tuple[int, ...]:
    if bucket not in SEED_BUCKETS:
        raise KeyError(f"unknown bucket {bucket!r}; "
                        f"available: {list(SEED_BUCKETS)}")
    return SEED_BUCKETS[bucket]


# --- Aggregation -----------------------------------------------------------

def aggregate(metrics_list: List[TeamMetrics]) -> Dict[str, Any]:
    if not metrics_list:
        return {}
    n = len(metrics_list)

    def _avg(getter):
        return sum(getter(m) for m in metrics_list) / n

    def _frac(pred):
        return sum(1.0 for m in metrics_list if pred(m)) / n

    def _std(getter, mean):
        var = sum((getter(m) - mean) ** 2 for m in metrics_list) / max(n - 1, 1)
        return math.sqrt(var)

    avg_reward = _avg(lambda m: m.cumulative_reward)
    role_totals: Dict[str, int] = {}
    for m in metrics_list:
        for role, count in m.role_action_counts.items():
            role_totals[role] = role_totals.get(role, 0) + count
    total_actions = max(sum(role_totals.values()), 1)

    return {
        "episodes": n,
        "win_rate": _frac(lambda m: m.won),
        "objective_completion_rate": _frac(lambda m: m.objective_completed),
        "survival_rate": _frac(lambda m: m.survived),

        "avg_reward": avg_reward,
        "std_reward": _std(lambda m: m.cumulative_reward, avg_reward),
        "avg_final_turn": _avg(lambda m: m.final_turn),
        "avg_steps": _avg(lambda m: m.steps),

        "avg_peak_cities": _avg(lambda m: m.peak_cities),
        "avg_peak_units": _avg(lambda m: m.peak_units),
        "avg_final_cities": _avg(lambda m: m.final_cities),
        "avg_score_delta": _avg(lambda m: m.score_delta()),
        "avg_tech_progress": _avg(lambda m: m.tech_progress()),

        "avg_enemy_units_killed": _avg(lambda m: m.enemy_units_killed),
        "avg_own_units_lost": _avg(lambda m: m.own_units_lost),
        "kill_loss_ratio": (_avg(lambda m: m.enemy_units_killed)
                             / max(_avg(lambda m: m.own_units_lost), 1.0)),

        "role_action_share": {
            k: v / total_actions for k, v in role_totals.items()
        },
        "buckets": {
            b: sum(1 for m in metrics_list if m.bucket == b)
            for b in ("train", "val", "test")
        },
    }
