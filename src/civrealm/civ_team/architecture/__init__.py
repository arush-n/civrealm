"""Architecture contracts for CivTeam multiagent coordination.

The package exports are lazy on purpose. Runtime modules such as the blackboard
need lightweight contracts like information-flow types during import, while the
full agent-design registry imports government and strategy modules. Eagerly
loading everything creates circular imports; lazy exports keep the boundaries
usable without hiding the public API.
"""
from __future__ import annotations

from importlib import import_module
from typing import Dict


_EXPORTS: Dict[str, str] = {
    "AGENT_DESIGN_SPECS": "civrealm.civ_team.architecture.agent_design",
    "AgentDesignSpec": "civrealm.civ_team.architecture.agent_design",
    "audit_trace_against_design": "civrealm.civ_team.architecture.agent_design",
    "design_matrix": "civrealm.civ_team.architecture.agent_design",
    "swarm_effectiveness_snapshot": "civrealm.civ_team.architecture.agent_design",
    "validate_agent_design": "civrealm.civ_team.architecture.agent_design",
    "AgentLocalState": "civrealm.civ_team.architecture.agent_state",
    "AgentStateStore": "civrealm.civ_team.architecture.agent_state",
    "RolePersona": "civrealm.civ_team.architecture.persona",
    "persona_for_agent": "civrealm.civ_team.architecture.persona",
    "agenda_from_goal": "civrealm.civ_team.architecture.council_router",
    "apply_council_decision": "civrealm.civ_team.architecture.council_router",
    "live_role_handoffs": "civrealm.civ_team.architecture.council_router",
    "proposals_for_goal": "civrealm.civ_team.architecture.council_router",
    "route_goal_through_council": "civrealm.civ_team.architecture.council_router",
    "CouncilDecision": "civrealm.civ_team.architecture.ecosystem",
    "CouncilProposal": "civrealm.civ_team.architecture.ecosystem",
    "CouncilVote": "civrealm.civ_team.architecture.ecosystem",
    "EcosystemState": "civrealm.civ_team.architecture.ecosystem",
    "OfficeHolder": "civrealm.civ_team.architecture.ecosystem",
    "OfficeSpec": "civrealm.civ_team.architecture.ecosystem",
    "advance_succession": "civrealm.civ_team.architecture.ecosystem",
    "default_ecosystem": "civrealm.civ_team.architecture.ecosystem",
    "run_council_vote": "civrealm.civ_team.architecture.ecosystem",
    "validate_ecosystem": "civrealm.civ_team.architecture.ecosystem",
    "ADA_COMPACT": "civrealm.civ_team.architecture.identity",
    "CivilizationIdentity": "civrealm.civ_team.architecture.identity",
    "HandoffLedger": "civrealm.civ_team.architecture.handoff",
    "HandoffPacket": "civrealm.civ_team.architecture.handoff",
    "summarize_handoffs": "civrealm.civ_team.architecture.handoff",
    "InformationFlowBus": "civrealm.civ_team.architecture.information_flow",
    "InformationSignal": "civrealm.civ_team.architecture.information_flow",
    "summarize_information_flow": "civrealm.civ_team.architecture.information_flow",
    "ROLE_CONTRACTS": "civrealm.civ_team.architecture.ownership",
    "annotate_proposal_ownership": "civrealm.civ_team.architecture.ownership",
    "ownership_snapshot": "civrealm.civ_team.architecture.ownership",
    "validate_proposal_ownership": "civrealm.civ_team.architecture.ownership",
    "SourceGovernance": "civrealm.civ_team.architecture.source_governance",
    "action_complexity": "civrealm.civ_team.architecture.source_governance",
    "proposal_source": "civrealm.civ_team.architecture.source_governance",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
