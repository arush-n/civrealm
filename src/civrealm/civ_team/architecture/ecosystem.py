"""Council ecosystem contracts for separated CivTeam agents.

This module models the civilization as many offices with separate jurisdictions.
Offices may debate macro doctrine, but env actions still belong to tensor/role
executors and the arbiter. The contract is CK3-like in one narrow sense:
office holders have age, tenure, legitimacy, and succession while the
civilization identity remains stable.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Mapping, Sequence, Tuple

from civrealm.civ_team.architecture.identity import ADA_COMPACT


MACRO_DOMAINS = ("expansion", "war", "diplomacy", "science", "economy", "domestic")
EXECUTOR_SURFACES = ("military_unit", "civilian_unit", "city", "gov")


@dataclass(frozen=True)
class OfficeSpec:
    name: str
    agent_type: str
    jurisdiction: str
    divergence_axis: str
    memory_namespace: str
    vote_domains: Tuple[str, ...] = ()
    can_vote: bool = True
    can_emit_env_actions: bool = False
    env_surfaces: Tuple[str, ...] = ()
    intersects_at: Tuple[str, ...] = ("council_vote", "handoff_ledger", "shared_identity")

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OfficeHolder:
    office: str
    name: str
    age: int
    tenure: int
    legitimacy: float
    loyalty_to_identity: float
    risk_tolerance: float
    doctrine_bias: Dict[str, float]
    predecessor: str = ""
    active: bool = True
    personality: Dict[str, float] | None = None
    temperament: str = "pragmatic"
    faction: str = "institutionalist"
    ambition: str = "serve_office"
    ambition_score: float = 0.35
    career_rank: int = 1

    def voting_weight(self) -> float:
        if not self.active:
            return 0.0
        age_drag = max(0.65, 1.0 - max(0, self.age - 62) * 0.015)
        return max(0.05, self.legitimacy * self.loyalty_to_identity * age_drag)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CouncilProposal:
    proposal_id: str
    proposer: str
    agenda_domain: str
    doctrine: str
    summary: str
    executor_roles: Tuple[str, ...] = ()
    risk: float = 0.2
    identity_alignment: float = 0.8
    env_ctrl_type: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CouncilVote:
    voter: str
    proposal_id: str
    score: float
    reason: str

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CouncilDecision:
    agenda_domain: str
    winner: CouncilProposal
    votes: Tuple[CouncilVote, ...]
    executor_handoffs: Tuple[Dict[str, Any], ...]
    rejected_proposals: Tuple[Dict[str, Any], ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {
            "agenda_domain": self.agenda_domain,
            "winner": self.winner.as_dict(),
            "votes": [vote.as_dict() for vote in self.votes],
            "executor_handoffs": list(self.executor_handoffs),
            "rejected_proposals": list(self.rejected_proposals),
        }


@dataclass(frozen=True)
class EcosystemState:
    identity_id: str
    turn: int
    offices: Dict[str, OfficeSpec]
    holders: Dict[str, OfficeHolder]
    decision_history: Tuple[Dict[str, Any], ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {
            "identity_id": self.identity_id,
            "turn": self.turn,
            "offices": {k: v.as_dict() for k, v in self.offices.items()},
            "holders": {k: v.as_dict() for k, v in self.holders.items()},
            "decision_history": list(self.decision_history),
        }


DEFAULT_OFFICES: Dict[str, OfficeSpec] = {
    "strategist_chair": OfficeSpec("strategist_chair", "llm_council", "agenda", "civilization synthesis", "office.strategist", MACRO_DOMAINS),
    "frontier_commissioner": OfficeSpec("frontier_commissioner", "llm_council", "settlement", "frontier growth", "office.frontier", ("expansion", "domestic")),
    "war_minister": OfficeSpec("war_minister", "llm_council", "security", "deterrence and controlled force", "office.war", ("war", "diplomacy")),
    "foreign_minister": OfficeSpec("foreign_minister", "llm_council", "foreign_relations", "treaties and trust", "office.foreign", ("diplomacy", "war")),
    "science_minister": OfficeSpec("science_minister", "llm_council", "research", "research compounding", "office.science", ("science", "economy")),
    "treasury_minister": OfficeSpec("treasury_minister", "llm_council", "economy", "budget discipline", "office.treasury", ("economy", "domestic")),
    "domestic_prefect": OfficeSpec("domestic_prefect", "advisor", "cities", "city stability", "office.domestic", ("domestic",), can_vote=True),
    "threat_analyst": OfficeSpec("threat_analyst", "advisor", "fronts", "threat evidence", "office.threat", can_vote=False),
    "settlement_surveyor": OfficeSpec("settlement_surveyor", "advisor", "land", "site quality", "office.survey", can_vote=False),
    "public_mood": OfficeSpec("public_mood", "advisor", "legitimacy", "domestic consent and unrest", "office.public_mood", ("domestic",), can_vote=False),
    "ambition_broker": OfficeSpec("ambition_broker", "advisor", "career politics", "promotion pressure and faction bargaining", "office.ambition", can_vote=False),
    "succession_council": OfficeSpec("succession_council", "advisor", "succession", "regime continuity and office turnover", "office.succession", can_vote=False),
    "strategy_tutor": OfficeSpec("strategy_tutor", "advisor", "long_horizon", "gameplay doctrine coaching", "office.strategy_tutor", can_vote=False),
    "neutral_scribe": OfficeSpec("neutral_scribe", "system_scribe", "history", "unbiased record", "office.scribe", can_vote=False),
    "military_executor": OfficeSpec("military_executor", "tensor_executor", "military_unit", "tactical execution", "executor.military", can_vote=False, can_emit_env_actions=True, env_surfaces=("military_unit",)),
    "engineer_executor": OfficeSpec("engineer_executor", "tensor_executor", "civilian_unit", "worker and settler execution", "executor.engineer", can_vote=False, can_emit_env_actions=True, env_surfaces=("civilian_unit",)),
    "governor_executor": OfficeSpec("governor_executor", "tensor_executor", "city", "production execution", "executor.governor", can_vote=False, can_emit_env_actions=True, env_surfaces=("city",)),
    "economy_executor": OfficeSpec("economy_executor", "tensor_executor", "gov", "budget execution", "executor.economy", can_vote=False, can_emit_env_actions=True, env_surfaces=("gov",)),
}


def default_ecosystem(turn: int = 0, seed: int | str = "ada_compact") -> EcosystemState:
    holders = {
        office: generate_office_holder(office, spec, seed=f"{seed}:{turn}:{i}")
        for i, (office, spec) in enumerate(DEFAULT_OFFICES.items())
    }
    return EcosystemState(ADA_COMPACT.identity_id, int(turn), dict(DEFAULT_OFFICES), holders)


def generate_office_holder(office: str,
                           spec: OfficeSpec,
                           *,
                           seed: int | str,
                           predecessor: str = "",
                           career_rank: int | None = None) -> OfficeHolder:
    """Create a deterministic-random office holder with bounded traits."""

    rng = random.Random(_stable_seed(seed, office))
    personality = {
        "openness": round(rng.uniform(0.25, 0.85), 4),
        "discipline": round(rng.uniform(0.35, 0.90), 4),
        "coalition": round(rng.uniform(0.20, 0.85), 4),
        "honor": round(rng.uniform(0.45, 0.95), 4),
        "power_drive": round(rng.uniform(0.10, 0.85), 4),
    }
    faction = _faction_for(spec, personality)
    temperament = _temperament_for(personality)
    rank = career_rank if career_rank is not None else _career_rank_for(spec)
    ambition_score = _clip(0.25 + 0.55 * personality["power_drive"] + 0.15 * (1.0 - personality["discipline"]))
    return OfficeHolder(
        office=office,
        name=_generated_name(rng, office),
        age=rng.randint(32, 61),
        tenure=rng.randint(0, 5),
        legitimacy=round(rng.uniform(0.56, 0.82), 4),
        loyalty_to_identity=round(rng.uniform(0.74, 0.94), 4),
        risk_tolerance=round(_clip(0.15 + 0.65 * personality["openness"] + 0.20 * personality["power_drive"] - 0.20 * personality["discipline"]), 4),
        doctrine_bias=_doctrine_bias_from_traits(spec, personality),
        predecessor=predecessor,
        personality=personality,
        temperament=temperament,
        faction=faction,
        ambition=_ambition_for(spec, personality, rank),
        ambition_score=round(ambition_score, 4),
        career_rank=rank,
    )


def validate_ecosystem(state: EcosystemState) -> Dict[str, Any]:
    issues = []
    namespaces = [spec.memory_namespace for spec in state.offices.values()]
    if len(namespaces) != len(set(namespaces)):
        issues.append("memory namespaces must be unique")
    surfaces = sorted({surface for spec in state.offices.values() for surface in spec.env_surfaces})
    for name, spec in state.offices.items():
        if spec.can_emit_env_actions and spec.can_vote:
            issues.append(f"{name} cannot both vote and emit env actions")
        if spec.agent_type == "advisor" and spec.can_emit_env_actions:
            issues.append(f"{name} advisor cannot emit env actions")
        if state.holders[name].loyalty_to_identity < 0.5:
            issues.append(f"{name} holder loyalty below identity floor")
        if state.holders[name].personality is None:
            issues.append(f"{name} holder missing personality")
    return {
        "ok": not issues and surfaces == sorted(EXECUTOR_SURFACES),
        "issues": issues,
        "office_count": len(state.offices),
        "voting_offices": sorted(n for n, s in state.offices.items() if s.can_vote),
        "executor_offices": sorted(n for n, s in state.offices.items() if s.can_emit_env_actions),
        "covered_executor_surfaces": surfaces,
        "identity_id": state.identity_id,
    }


def run_council_vote(state: EcosystemState,
                     agenda_domain: str,
                     proposals: Sequence[CouncilProposal]) -> CouncilDecision:
    agenda_domain = str(agenda_domain)
    accepted, rejected = _filter_macro_proposals(proposals, agenda_domain)
    if not accepted:
        raise ValueError(f"no accepted macro proposals for {agenda_domain!r}")
    votes = []
    totals = {proposal.proposal_id: 0.0 for proposal in accepted}
    for office, spec in state.offices.items():
        holder = state.holders[office]
        if not spec.can_vote or agenda_domain not in spec.vote_domains:
            continue
        scored = [_score_proposal(spec, holder, proposal) for proposal in accepted]
        proposal, score, reason = max(scored, key=lambda row: row[1])
        weight = holder.voting_weight()
        totals[proposal.proposal_id] += score * weight
        votes.append(CouncilVote(office, proposal.proposal_id, round(score * weight, 4), reason))
    winner = max(accepted, key=lambda proposal: totals[proposal.proposal_id])
    handoffs = tuple(
        {"recipient": role, "kind": "macro_directive", "agenda_domain": agenda_domain,
         "proposal_id": winner.proposal_id, "doctrine": winner.doctrine}
        for role in winner.executor_roles
    )
    return CouncilDecision(agenda_domain, winner, tuple(votes), handoffs, tuple(rejected))


def advance_succession(state: EcosystemState,
                       *,
                       years: int = 1,
                       retirement_age: int = 72) -> EcosystemState:
    holders = {}
    for office, holder in state.holders.items():
        aged = replace(holder, age=holder.age + years, tenure=holder.tenure + years)
        instability = aged.legitimacy < 0.2 or (
            aged.ambition_score >= 0.82 and aged.loyalty_to_identity < 0.70
        )
        if aged.age >= retirement_age or instability:
            aged = generate_office_holder(
                office,
                state.offices[office],
                seed=f"{state.identity_id}:{state.turn}:{office}:{holder.name}:{years}",
                predecessor=holder.name,
                career_rank=max(1, holder.career_rank),
            )
        holders[office] = aged
    return replace(state, turn=state.turn + years, holders=holders)


def advance_society_for_turn(state: EcosystemState,
                             turn: int,
                             *,
                             turns_per_year: int = 10,
                             retirement_age: int = 72) -> EcosystemState:
    """Advance holder ages only when enough Freeciv turns have elapsed."""

    if turns_per_year <= 0:
        return state
    target_year = max(0, int(turn) // int(turns_per_year))
    years = target_year - int(state.turn)
    if years <= 0:
        return state
    return advance_succession(state, years=years, retirement_age=retirement_age)


def _filter_macro_proposals(proposals: Sequence[CouncilProposal],
                            agenda_domain: str) -> Tuple[list[CouncilProposal], list[Dict[str, Any]]]:
    accepted, rejected = [], []
    for proposal in proposals:
        if proposal.env_ctrl_type:
            rejected.append({"proposal": proposal.as_dict(), "reason": "council proposals cannot be env actions"})
        elif proposal.agenda_domain != agenda_domain:
            rejected.append({"proposal": proposal.as_dict(), "reason": "wrong agenda domain"})
        else:
            accepted.append(proposal)
    return accepted, rejected


def _score_proposal(spec: OfficeSpec,
                    holder: OfficeHolder,
                    proposal: CouncilProposal) -> Tuple[CouncilProposal, float, str]:
    domain = 0.35 if proposal.agenda_domain in spec.vote_domains else 0.0
    doctrine = float(holder.doctrine_bias.get(proposal.doctrine, 0.0))
    identity = 0.5 * max(0.0, min(1.0, proposal.identity_alignment))
    risk = -0.35 * max(0.0, proposal.risk) * (1.0 - holder.risk_tolerance)
    ambition = 0.06 * holder.ambition_score if proposal.doctrine in holder.ambition else 0.0
    coalition = 0.04 * float((holder.personality or {}).get("coalition", 0.5))
    score = domain + doctrine + identity + risk + ambition + coalition
    return proposal, score, f"{spec.jurisdiction} weighed identity, doctrine, risk, and office ambition"


def _holder_name(office: str) -> str:
    return "Ada " + " ".join(part.capitalize() for part in office.split("_"))


def _default_bias(spec: OfficeSpec) -> Dict[str, float]:
    return {
        "expansion": 0.14 if "expansion" in spec.vote_domains else 0.0,
        "military": 0.14 if "war" in spec.vote_domains else 0.0,
        "diplomacy": 0.14 if "diplomacy" in spec.vote_domains else 0.0,
        "science": 0.14 if "science" in spec.vote_domains else 0.0,
        "economy": 0.14 if "economy" in spec.vote_domains else 0.0,
        "domestic": 0.14 if "domestic" in spec.vote_domains else 0.0,
    }


def _stable_seed(seed: int | str, office: str) -> int:
    raw = f"{seed}:{office}".encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:12], 16)


def _generated_name(rng: random.Random, office: str) -> str:
    first = ["Mira", "Ilya", "Sana", "Tomas", "Edda", "Rafi", "Nadia", "Orin", "Lea", "Basil"]
    style = ["Stone", "River", "Vale", "Crown", "Ash", "Harbor", "Field", "Iron", "Dawn", "Sage"]
    title = " ".join(part.capitalize() for part in office.split("_")[:2])
    return f"{rng.choice(first)} {rng.choice(style)} of {title}"


def _faction_for(spec: OfficeSpec, personality: Mapping[str, float]) -> str:
    if "war" in spec.vote_domains or personality.get("discipline", 0.0) >= 0.78:
        return "security_bloc"
    if "expansion" in spec.vote_domains or spec.jurisdiction in {"settlement", "land"}:
        return "frontier_bloc"
    if "science" in spec.vote_domains or personality.get("openness", 0.0) >= 0.75:
        return "technocratic_bloc"
    if "diplomacy" in spec.vote_domains or personality.get("coalition", 0.0) >= 0.70:
        return "diplomatic_bloc"
    return "institutionalist"


def _temperament_for(personality: Mapping[str, float]) -> str:
    if personality.get("power_drive", 0.0) >= 0.70 and personality.get("discipline", 0.0) < 0.55:
        return "restless climber"
    if personality.get("discipline", 0.0) >= 0.75:
        return "methodical operator"
    if personality.get("coalition", 0.0) >= 0.70:
        return "coalition builder"
    if personality.get("openness", 0.0) >= 0.72:
        return "experimental reformer"
    return "pragmatic administrator"


def _career_rank_for(spec: OfficeSpec) -> int:
    if spec.agent_type == "llm_council":
        return 3
    if spec.agent_type == "advisor":
        return 2
    return 1


def _ambition_for(spec: OfficeSpec, personality: Mapping[str, float], rank: int) -> str:
    if personality.get("power_drive", 0.0) >= 0.72 and rank < 3:
        return "seek_cabinet_promotion"
    if "expansion" in spec.vote_domains:
        return "expand_frontier_influence"
    if "war" in spec.vote_domains:
        return "secure_security_mandate"
    if "science" in spec.vote_domains:
        return "win_technocratic_mandate"
    if "diplomacy" in spec.vote_domains:
        return "build_treaty_coalition"
    return "serve_office"


def _doctrine_bias_from_traits(spec: OfficeSpec,
                               personality: Mapping[str, float]) -> Dict[str, float]:
    bias = _default_bias(spec)
    bias["expansion"] += 0.05 * personality.get("openness", 0.0)
    bias["military"] += 0.05 * personality.get("discipline", 0.0)
    bias["diplomacy"] += 0.05 * personality.get("coalition", 0.0)
    bias["science"] += 0.05 * personality.get("openness", 0.0)
    bias["economy"] += 0.04 * personality.get("discipline", 0.0)
    return {key: round(_clip(value), 4) for key, value in bias.items()}


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
