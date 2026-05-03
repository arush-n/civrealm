"""Role ownership and intersection contracts for CivTeam.

The goal is a clean hierarchy:

raw obs/info -> specialist/advisor local inference -> blackboard summaries
             -> arbiter/fusion -> one env action

Roles should not talk sideways or compete for the same slice of the game unless
the contract marks that slice as an explicit intersection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple


@dataclass(frozen=True)
class RoleContract:
    role: str
    owns_ctrl_types: Tuple[str, ...] = ()
    writes: Tuple[str, ...] = ()
    reads: Tuple[str, ...] = ()
    may_emit_actions: bool = True
    description: str = ""


@dataclass(frozen=True)
class OwnershipCheck:
    ok: bool
    role: str
    ctrl_type: str
    domain: str
    primary_owner: str
    intersection: bool
    reason: str
    shared_fields: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "role": self.role,
            "ctrl_type": self.ctrl_type,
            "domain": self.domain,
            "primary_owner": self.primary_owner,
            "intersection": self.intersection,
            "reason": self.reason,
            "shared_fields": list(self.shared_fields),
        }


ROLE_CONTRACTS: Dict[str, RoleContract] = {
    "strategist": RoleContract(
        "strategist",
        writes=(
            "goals",
            "opening_plan",
            "strategy_directive",
            "world_delta",
            "doctrine_journal",
            "plan_ledger",
        ),
        reads=(
            "state_summary",
            "environment_frame",
            "foreign_relations",
            "fronts",
            "world_delta",
            "doctrine_journal",
            "plan_ledger",
        ),
        may_emit_actions=False,
        description="LLM/heuristic long-horizon manager; writes goals upward.",
    ),
    "threat_map": RoleContract(
        "threat_map",
        writes=("fronts",),
        reads=("foreign_relations",),
        may_emit_actions=False,
        description="Advisor that compresses opponent pressure.",
    ),
    "city_plan": RoleContract(
        "city_plan",
        writes=("city_plans",),
        reads=("goals", "fronts", "settlement_planner", "defense_planner", "city"),
        may_emit_actions=False,
        description="Advisor that creates city-local production intent.",
    ),
    "settlement_planner": RoleContract(
        "settlement_planner",
        writes=("subagent_reports", "memory"),
        reads=("goals", "city", "unit"),
        may_emit_actions=False,
        description="Advisor that plans expansion pressure without moving settlers.",
    ),
    "mechanics_tutor": RoleContract(
        "mechanics_tutor",
        writes=("subagent_reports", "latent_requests", "memory"),
        reads=("goals", "city", "unit", "legal_actions"),
        may_emit_actions=False,
        description="Advisor that turns Freeciv mechanics into parent-level hints.",
    ),
    "public_mood": RoleContract(
        "public_mood",
        writes=("subagent_reports", "latent_requests", "memory"),
        reads=("goals", "city", "fronts"),
        may_emit_actions=False,
        description="Advisor that tracks domestic consent and legitimacy pressure.",
    ),
    "ambition_broker": RoleContract(
        "ambition_broker",
        writes=("subagent_reports", "latent_requests", "memory"),
        reads=("ecosystem", "government_plan"),
        may_emit_actions=False,
        description="Advisor that surfaces faction ambition and career pressure.",
    ),
    "succession_council": RoleContract(
        "succession_council",
        writes=("subagent_reports", "latent_requests", "memory"),
        reads=("ecosystem", "government_plan"),
        may_emit_actions=False,
        description="Advisor that watches regime continuity and office turnover risk.",
    ),
    "strategy_tutor": RoleContract(
        "strategy_tutor",
        writes=("subagent_reports", "latent_requests", "memory"),
        reads=("goals", "city", "fronts", "legal_actions"),
        may_emit_actions=False,
        description="Advisor that frames long-horizon gameplay doctrine questions.",
    ),
    "cartographer_logistics": RoleContract(
        "cartographer_logistics",
        writes=("logistics_plan", "subagent_reports", "latent_requests", "memory"),
        reads=("map", "city", "unit", "legal_actions", "fronts"),
        may_emit_actions=False,
        description="Advisor that compresses map/frontier logistics for expansion executors.",
    ),
    "city_health_monitor": RoleContract(
        "city_health_monitor",
        writes=("city_health_plan", "subagent_reports", "latent_requests", "memory"),
        reads=("city", "legal_actions", "fronts"),
        may_emit_actions=False,
        description="Advisor that surfaces population, food, unrest, disease, and city option pressure.",
    ),
    "territory_manager": RoleContract(
        "territory_manager",
        writes=("territory_plan", "subagent_reports", "latent_requests", "memory"),
        reads=("map", "city", "unit", "legal_actions", "city_health_plan", "fronts"),
        may_emit_actions=False,
        description="Advisor that splits frontier, route, worker, and scouting territory work orders.",
    ),
    "intelligence_director": RoleContract(
        "intelligence_director",
        writes=("opponent_beliefs", "subagent_reports", "latent_requests", "memory"),
        reads=("foreign_relations", "others_player", "others_unit", "others_city", "dipl"),
        may_emit_actions=False,
        description="Advisor that models rival beliefs, intentions, trust, and negotiation posture.",
    ),
    "verification_auditor": RoleContract(
        "verification_auditor",
        writes=("verification_audit", "subagent_reports", "latent_requests", "memory"),
        reads=("metrics", "interaction_trace", "city", "government_plan"),
        may_emit_actions=False,
        description="Advisor that audits source mix and outcome progress before promotion.",
    ),
    "war_games_council": RoleContract(
        "war_games_council",
        writes=("wargame_forecasts", "subagent_reports", "memory"),
        reads=("goals", "fronts", "logistics_plan", "legal_actions"),
        may_emit_actions=False,
        description="Advisor that makes bounded abstract forecasts for agenda tradeoffs.",
    ),
    "mcts_rollout_planner": RoleContract(
        "mcts_rollout_planner",
        writes=("rollout_plan", "subagent_reports", "latent_requests", "memory"),
        reads=("goals", "fronts", "logistics_plan", "territory_plan", "city_health_plan", "legal_actions"),
        may_emit_actions=False,
        description="Advisor that ranks abstract future-state agendas through bounded rollout simulation.",
    ),
    "historian_archivist": RoleContract(
        "historian_archivist",
        writes=("historical_doctrine", "subagent_reports", "memory"),
        reads=("recent_events", "subagent_reports", "memory"),
        may_emit_actions=False,
        description="Advisor that compresses recent events into durable doctrine.",
    ),
    "training_director": RoleContract(
        "training_director",
        writes=("training_priorities", "subagent_reports", "memory"),
        reads=("metrics", "tensor_agent_counts", "source_counts"),
        may_emit_actions=False,
        description="Advisor that maps runtime evidence to training priorities.",
    ),
    "defense_planner": RoleContract(
        "defense_planner",
        writes=("subagent_reports", "memory"),
        reads=("fronts", "foreign_relations", "unit", "city"),
        may_emit_actions=False,
        description="Advisor that turns front pressure into defensive priorities.",
    ),
    "diplomacy_review": RoleContract(
        "diplomacy_review",
        writes=("subagent_reports", "latent_requests", "review_decisions", "memory"),
        reads=("foreign_relations", "fronts", "government_plan", "proposal"),
        may_emit_actions=False,
        description="Advisor that reviews treaty actions and asks parent authority for veto/warn.",
    ),
    "research_planner": RoleContract(
        "research_planner",
        writes=("subagent_reports", "memory"),
        reads=("goals", "fronts", "tech"),
        may_emit_actions=False,
        description="Advisor that ranks research intent for Strategist/Science.",
    ),
    "economy_planner": RoleContract(
        "economy_planner",
        writes=("subagent_reports", "memory"),
        reads=("goals", "player", "gov"),
        may_emit_actions=False,
        description="Advisor that summarizes government and tax posture.",
    ),
    "interaction_budget": RoleContract(
        "interaction_budget",
        writes=("strategic_flags",),
        reads=("goals", "fronts", "foreign_relations"),
        may_emit_actions=False,
        description="Advisor that routes expensive reasoning only when useful.",
    ),
    "diplomat": RoleContract(
        "diplomat",
        owns_ctrl_types=("dipl", "player"),
        reads=("goals", "foreign_relations", "strategic_flags"),
        description="Owns diplomacy actions and LLM treaty choices.",
    ),
    "military": RoleContract(
        "military",
        owns_ctrl_types=("unit",),
        reads=("goals", "opening_plan", "strategy_directive", "environment_frame", "fronts", "foreign_relations"),
        description="Owns combat-capable unit actions.",
    ),
    "engineer": RoleContract(
        "engineer",
        owns_ctrl_types=("unit",),
        reads=("goals", "opening_plan", "strategy_directive", "environment_frame", "city_plans"),
        description="Owns workers, settlers, explorers, and infrastructure units.",
    ),
    "governor": RoleContract(
        "governor",
        owns_ctrl_types=("city",),
        reads=("goals", "opening_plan", "strategy_directive", "environment_frame", "city_plans", "fronts"),
        description="Owns city production and city-level actions.",
    ),
    "science": RoleContract(
        "science",
        owns_ctrl_types=("tech",),
        reads=("goals",),
        description="Owns technology choices.",
    ),
    "economy": RoleContract(
        "economy",
        owns_ctrl_types=("gov",),
        reads=("goals", "strategy_directive", "environment_frame", "fronts"),
        description="Owns government and tax-rate choices.",
    ),
    "utility": RoleContract(
        "utility",
        owns_ctrl_types=("unit", "city", "tech", "gov", "dipl", "player"),
        reads=("completed_actors_this_turn",),
        description="Last-resort fallback; should not override specialists.",
    ),
}

CTRL_PRIMARY_OWNER: Dict[str, str] = {
    "city": "governor",
    "tech": "science",
    "gov": "economy",
    "dipl": "diplomat",
    "player": "diplomat",
}

INTERSECTION_FIELDS: Dict[str, Tuple[str, ...]] = {
    "city": ("goals", "opening_plan", "strategy_directive", "environment_frame", "city_plans", "fronts"),
    "dipl": ("goals", "foreign_relations", "strategic_flags"),
    "player": ("goals", "foreign_relations", "strategic_flags"),
    "military_unit": ("goals", "opening_plan", "strategy_directive", "environment_frame", "fronts", "foreign_relations"),
    "civilian_unit": ("goals", "opening_plan", "strategy_directive", "environment_frame", "city_plans"),
    "utility_fallback": ("completed_actors_this_turn",),
}


def annotate_proposal_ownership(proposal: Any) -> OwnershipCheck:
    check = validate_proposal_ownership(proposal)
    extra = getattr(proposal, "extra", None)
    if isinstance(extra, dict):
        extra["ownership"] = check.as_dict()
    return check


def validate_proposal_ownership(proposal: Any) -> OwnershipCheck:
    role = str(getattr(proposal, "role_name", "unknown"))
    ctrl_type = str(getattr(proposal, "ctrl_type", "unknown"))
    contract = ROLE_CONTRACTS.get(role)
    if contract is None:
        return OwnershipCheck(
            False, role, ctrl_type, ctrl_type, "unknown", False,
            f"role {role!r} has no ownership contract",
        )
    if not contract.may_emit_actions:
        return OwnershipCheck(
            False, role, ctrl_type, ctrl_type, role, False,
            f"role {role!r} is an upstream advisor and may not emit env actions",
        )
    if ctrl_type not in contract.owns_ctrl_types:
        return OwnershipCheck(
            False, role, ctrl_type, ctrl_type,
            CTRL_PRIMARY_OWNER.get(ctrl_type, "unknown"),
            False,
            f"{role!r} does not own ctrl_type {ctrl_type!r}",
        )

    domain = _domain_for(proposal)
    primary_owner = _primary_owner_for(domain, ctrl_type)
    ok = role == primary_owner or role == "utility"
    reason = "primary owner" if role == primary_owner else "utility fallback"
    if not ok:
        reason = f"{role!r} proposed for {domain!r}, owned by {primary_owner!r}"
    intersection = domain in INTERSECTION_FIELDS and role != "utility"
    shared_fields = INTERSECTION_FIELDS.get(
        domain,
        INTERSECTION_FIELDS["utility_fallback"] if role == "utility" else (),
    )
    return OwnershipCheck(
        ok=ok,
        role=role,
        ctrl_type=ctrl_type,
        domain=domain,
        primary_owner=primary_owner,
        intersection=intersection,
        reason=reason,
        shared_fields=shared_fields,
    )


def ownership_snapshot() -> Dict[str, Any]:
    return {
        "roles": {
            role: {
                "owns_ctrl_types": list(contract.owns_ctrl_types),
                "writes": list(contract.writes),
                "reads": list(contract.reads),
                "may_emit_actions": contract.may_emit_actions,
                "description": contract.description,
            }
            for role, contract in ROLE_CONTRACTS.items()
        },
        "intersections": {
            domain: list(fields)
            for domain, fields in INTERSECTION_FIELDS.items()
        },
    }


def _domain_for(proposal: Any) -> str:
    ctrl_type = str(getattr(proposal, "ctrl_type", "unknown"))
    role = str(getattr(proposal, "role_name", "unknown"))
    if ctrl_type != "unit":
        return ctrl_type
    if role == "military":
        return "military_unit"
    if role == "engineer":
        return "civilian_unit"
    if role == "utility":
        return "utility_fallback"
    extra = getattr(proposal, "extra", {}) or {}
    unit_class = str(extra.get("unit_class", ""))
    if unit_class in {"military", "combat"}:
        return "military_unit"
    if unit_class in {"civilian", "worker", "settler"}:
        return "civilian_unit"
    return "unit"


def _primary_owner_for(domain: str, ctrl_type: str) -> str:
    if domain == "military_unit":
        return "military"
    if domain == "civilian_unit":
        return "engineer"
    if domain == "utility_fallback":
        return "utility"
    return CTRL_PRIMARY_OWNER.get(ctrl_type, "unknown")
