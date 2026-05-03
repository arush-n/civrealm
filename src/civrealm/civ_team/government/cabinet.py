"""Cabinet departments for the CivTeam government hierarchy."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class CabinetDepartment:
    name: str
    theme: str
    purpose: str
    subdepartments: Tuple[str, ...]
    executor_roles: Tuple[str, ...]
    policy_pressure: str

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["subdepartments"] = list(self.subdepartments)
        data["executor_roles"] = list(self.executor_roles)
        return data


@dataclass(frozen=True)
class GovernmentCall:
    department: str
    subdepartment: str
    reason: str
    required: bool
    executor_roles: Tuple[str, ...]

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["executor_roles"] = list(self.executor_roles)
        return data


@dataclass(frozen=True)
class GovernmentPlan:
    turn: int
    leader_title: str
    regime_style: str
    agenda: str
    doctrine: str
    calls: Tuple[GovernmentCall, ...]
    skipped_departments: Tuple[str, ...]
    reasoning: str
    political_structure: Dict[str, Any] = field(default_factory=dict)
    latent_requests: Tuple[Dict[str, Any], ...] = field(default_factory=tuple)
    council_decision: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["calls"] = [call.as_dict() for call in self.calls]
        data["skipped_departments"] = list(self.skipped_departments)
        data["latent_requests"] = [dict(row) for row in self.latent_requests]
        data["council_decision"] = dict(self.council_decision)
        return data


CABINET_DEPARTMENTS: Dict[str, CabinetDepartment] = {
    "interior": CabinetDepartment(
        name="interior",
        theme="settlement, labor, roads, and land development",
        purpose="Grow the physical empire and convert settlers/workers into durable tempo.",
        subdepartments=(
            "settlement_planner",
            "cartographer_logistics",
            "territory_manager",
            "city_health_monitor",
            "mechanics_tutor",
            "strategy_tutor",
            "public_mood",
            "city_plan",
        ),
        executor_roles=("engineer", "governor"),
        policy_pressure="expansion",
    ),
    "defense": CabinetDepartment(
        name="defense",
        theme="border security, deterrence, and emergency mobilization",
        purpose="Keep cities alive and prevent expansion from becoming overextension.",
        subdepartments=("threat_map", "intelligence_director", "defense_planner", "diplomacy_review"),
        executor_roles=("military", "governor", "economy"),
        policy_pressure="military",
    ),
    "science": CabinetDepartment(
        name="science",
        theme="research agenda and institutional knowledge",
        purpose="Pick technology paths that compound the current doctrine.",
        subdepartments=("research_planner", "strategy_tutor", "historian_archivist"),
        executor_roles=("science", "governor"),
        policy_pressure="tech",
    ),
    "treasury": CabinetDepartment(
        name="treasury",
        theme="tax, science rate, production efficiency, and solvency",
        purpose="Keep the economy aligned with strategic pressure.",
        subdepartments=("economy_planner", "public_mood", "interaction_budget", "verification_auditor"),
        executor_roles=("economy", "governor"),
        policy_pressure="tech",
    ),
    "foreign_affairs": CabinetDepartment(
        name="foreign_affairs",
        theme="treaties, reputation, reciprocity, and rivals",
        purpose="Use diplomacy to buy safety, information, and trade opportunities.",
        subdepartments=("threat_map", "intelligence_director", "diplomacy_review", "defense_planner"),
        executor_roles=("diplomat", "military"),
        policy_pressure="diplomacy",
    ),
    "operations": CabinetDepartment(
        name="operations",
        theme="latency budget, handoff discipline, succession, and institutional continuity",
        purpose="Decide when expensive reasoning is justified and keep the regime stable.",
        subdepartments=(
            "interaction_budget",
            "ambition_broker",
            "succession_council",
            "verification_auditor",
            "mcts_rollout_planner",
            "war_games_council",
            "historian_archivist",
            "training_director",
        ),
        executor_roles=(),
        policy_pressure="development",
    ),
}
