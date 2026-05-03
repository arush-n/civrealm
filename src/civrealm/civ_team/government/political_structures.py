"""Political structure selection for CivTeam government routing.

The structures are runtime routing frames, not roleplay-only labels. They
determine which cabinet logic should dominate a decision surface while keeping
Freeciv legal masks and model-source governance binding.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

from pydantic import BaseModel, ConfigDict, Field


class PoliticalStructureCard(BaseModel):
    """A bounded, prompt-safe political operating structure."""

    model_config = ConfigDict(extra="forbid")

    name: str
    thesis: str
    trigger: str
    decision_rule: str
    authority_model: str = "majority_advice"
    veto_threshold: float = 0.75
    strengths: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    research_basis: list[str] = Field(default_factory=list)


STRUCTURES: Dict[str, PoliticalStructureCard] = {
    "frontier_cabinet": PoliticalStructureCard(
        name="frontier_cabinet",
        thesis="Early empire growth is treated as an interior ministry problem.",
        trigger="founding phase, low threat, available settler/city actions",
        decision_rule="leader prioritizes settlement_planner and city_plan; tensor engineers/governors execute",
        authority_model="executive_override_with_constitutional_floor",
        veto_threshold=0.85,
        strengths=["fast city count growth", "clear worker/governor ownership"],
        risks=["can overextend if threat_map is ignored"],
        research_basis=["FeUdal manager-worker goals", "SayCan language intent plus affordance"],
    ),
    "security_council": PoliticalStructureCard(
        name="security_council",
        thesis="Survival and deterrence temporarily override expansion tempo.",
        trigger="high defense pressure or visible hostile units/cities",
        decision_rule="defense and threat_map get veto-weighted context before interior actions",
        authority_model="defense_veto",
        veto_threshold=0.50,
        strengths=["prevents undefended expansion", "keeps military/governor aligned"],
        risks=["can stagnate if threats are overestimated"],
        research_basis=["game-theoretic deterrence", "Cicero-style strategic reasoning"],
    ),
    "technocratic_cabinet": PoliticalStructureCard(
        name="technocratic_cabinet",
        thesis="Research and economy are optimized as a coupled planning problem.",
        trigger="science or treasury pressures dominate while city survival is stable",
        decision_rule="research_planner and economy_planner constrain science and city production choices",
        authority_model="expert_warning",
        veto_threshold=0.80,
        strengths=["better unlock timing", "fewer isolated tech picks"],
        risks=["underbuilds units if military pressure changes suddenly"],
        research_basis=["ReAct tool-grounded planning", "Freeciv tech/government dependencies"],
    ),
    "foreign_ministry": PoliticalStructureCard(
        name="foreign_ministry",
        thesis="Diplomacy is handled as repeated-game relation management.",
        trigger="diplomacy pressure, contact, treaties, or visible rival relations",
        decision_rule="foreign_affairs calls threat_map before diplomat action proposals",
        authority_model="diplomatic_review_board",
        veto_threshold=0.65,
        strengths=["grounds treaty behavior", "supports reciprocal cooperation"],
        risks=["small LLMs may over-negotiate without legal affordances"],
        research_basis=["Diplomacy/Cicero negotiation split", "Freeciv treaty legality"],
    ),
    "cabinet_directive": PoliticalStructureCard(
        name="cabinet_directive",
        thesis="Balanced cabinet routing when no single pressure dominates.",
        trigger="mixed or low-confidence pressures",
        decision_rule="leader selects top departments by pressure and legal affordance",
        authority_model="majority_advice",
        veto_threshold=0.75,
        strengths=["stable default", "keeps all departments visible"],
        risks=["less decisive than specialized structures"],
        research_basis=["bounded multi-agent delegation", "CivRealm agent.act/env.step loop"],
    ),
}


def choose_political_structure(frame: Mapping[str, Any],
                               goal: Mapping[str, Any],
                               scores: Mapping[str, float]) -> Dict[str, Any]:
    """Choose the government operating structure for one decision surface."""
    pressures = frame.get("pressures") or {}
    affordances = frame.get("affordances") or {}
    facts = frame.get("facts") if isinstance(frame.get("facts"), Mapping) else {}
    phase = str(frame.get("phase") or "")
    if _num(pressures, "defense") >= 0.55 or _num(scores, "defense") >= 0.62:
        key = "security_council"
    elif (
        (phase in {"founding", "bootstrap"} or _num(facts, "cities") < 3 or affordances.get("can_found_city"))
        and _num(pressures, "defense") < 0.35
        and _num(goal, "diplomacy") < 0.50
    ):
        key = "frontier_cabinet"
    elif _num(goal, "diplomacy") >= 0.42 or (
        affordances.get("can_diplomacy") and _num(scores, "foreign_affairs") >= 0.62
    ):
        key = "foreign_ministry"
    elif _num(scores, "science") >= 0.58 or _num(scores, "treasury") >= 0.58:
        key = "technocratic_cabinet"
    else:
        key = "cabinet_directive"
    card = STRUCTURES[key]
    out = card.model_dump(mode="json")
    out["scores"] = {str(k): float(v) for k, v in scores.items()}
    return out


def _num(values: Mapping[str, Any], key: str) -> float:
    try:
        return float(values.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0
