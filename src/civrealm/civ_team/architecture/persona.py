"""Role persona projection from the council ecosystem.

Offices and holders are civilization institutions. Runtime roles need a compact
projection of those holders so prompts and policies can reflect institutional
style without giving personality the authority to bypass game constraints.
"""
from __future__ import annotations

from typing import Any, Dict

from pydantic import BaseModel, ConfigDict, Field


ROLE_OFFICE_MAP: Dict[str, str] = {
    "strategist": "strategist_chair",
    "diplomat": "foreign_minister",
    "science": "science_minister",
    "military": "war_minister",
    "engineer": "frontier_commissioner",
    "governor": "domestic_prefect",
    "economy": "treasury_minister",
    "threat_map": "threat_analyst",
    "settlement_planner": "settlement_surveyor",
    "defense_planner": "war_minister",
    "research_planner": "science_minister",
    "economy_planner": "treasury_minister",
    "city_plan": "domestic_prefect",
    "interaction_budget": "strategist_chair",
    "public_mood": "public_mood",
    "ambition_broker": "ambition_broker",
    "succession_council": "succession_council",
    "strategy_tutor": "strategy_tutor",
    "mechanics_tutor": "strategy_tutor",
    "diplomacy_review": "foreign_minister",
    "utility": "strategist_chair",
}


class RolePersona(BaseModel):
    """Bounded role-play/personality state for one agent."""

    model_config = ConfigDict(extra="forbid")

    agent: str
    office: str
    holder_name: str
    age: int
    tenure: int
    legitimacy: float
    loyalty_to_identity: float
    risk_tolerance: float
    doctrine_bias: Dict[str, float] = Field(default_factory=dict)
    temperament: str = "pragmatic administrator"
    faction: str = "institutionalist"
    ambition: str = "serve_office"
    ambition_score: float = 0.35
    career_rank: int = 1
    personality: Dict[str, float] = Field(default_factory=dict)
    behavioral_style: str
    constraints: Dict[str, bool] = Field(default_factory=dict)


def persona_for_agent(blackboard: Any, agent_name: str) -> Dict[str, Any]:
    """Return a JSON-safe persona projection for a runtime role/subagent."""

    agent = str(agent_name)
    ecosystem = getattr(blackboard, "ecosystem", None)
    office = ROLE_OFFICE_MAP.get(agent, agent)
    holder = getattr(ecosystem, "holders", {}).get(office) if ecosystem is not None else None
    if holder is None:
        return RolePersona(
            agent=agent,
            office=office,
            holder_name=f"Acting {agent}",
            age=40,
            tenure=0,
            legitimacy=0.5,
            loyalty_to_identity=0.8,
            risk_tolerance=0.35,
            doctrine_bias={},
            temperament="pragmatic administrator",
            faction="institutionalist",
            ambition="serve_office",
            ambition_score=0.35,
            career_rank=1,
            personality={},
            behavioral_style="institutional caretaker",
            constraints=_constraints(),
        ).model_dump(mode="json")
    persona = RolePersona(
        agent=agent,
        office=office,
        holder_name=str(getattr(holder, "name", f"Acting {agent}")),
        age=int(getattr(holder, "age", 40)),
        tenure=int(getattr(holder, "tenure", 0)),
        legitimacy=_clip(getattr(holder, "legitimacy", 0.5)),
        loyalty_to_identity=_clip(getattr(holder, "loyalty_to_identity", 0.8)),
        risk_tolerance=_clip(getattr(holder, "risk_tolerance", 0.35)),
        doctrine_bias={
            str(k): float(v)
            for k, v in dict(getattr(holder, "doctrine_bias", {}) or {}).items()
        },
        temperament=str(getattr(holder, "temperament", "pragmatic administrator")),
        faction=str(getattr(holder, "faction", "institutionalist")),
        ambition=str(getattr(holder, "ambition", "serve_office")),
        ambition_score=_clip(getattr(holder, "ambition_score", 0.35)),
        career_rank=int(getattr(holder, "career_rank", 1) or 1),
        personality={
            str(k): _clip(v)
            for k, v in dict(getattr(holder, "personality", {}) or {}).items()
        },
        behavioral_style=_behavioral_style(holder),
        constraints=_constraints(),
    )
    return persona.model_dump(mode="json")


def _behavioral_style(holder: Any) -> str:
    risk = _clip(getattr(holder, "risk_tolerance", 0.35))
    loyalty = _clip(getattr(holder, "loyalty_to_identity", 0.8))
    legitimacy = _clip(getattr(holder, "legitimacy", 0.5))
    if risk >= 0.65 and legitimacy >= 0.65:
        return "decisive reformer"
    if risk >= 0.55:
        return "opportunistic risk-taker"
    if loyalty >= 0.88:
        return "identity-loyal institutionalist"
    if legitimacy < 0.45:
        return "cautious caretaker"
    ambition = _clip(getattr(holder, "ambition_score", 0.35))
    if ambition >= 0.70:
        return f"{getattr(holder, 'temperament', 'ambitious operator')} with visible career ambition"
    return "pragmatic administrator"


def _constraints() -> Dict[str, bool]:
    return {
        "must_obey_legal_actions": True,
        "must_not_invent_state": True,
        "must_preserve_role_ownership": True,
        "personality_cannot_override_safety": True,
    }


def _clip(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    return max(0.0, min(1.0, number))
