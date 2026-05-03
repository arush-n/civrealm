"""Government-themed orchestration for CivTeam.

Exports are lazy to keep the cabinet registry importable by architecture tests
without also loading strategy/runtime modules during blackboard initialization.
"""
from __future__ import annotations

from importlib import import_module
from typing import Dict


_EXPORTS: Dict[str, str] = {
    "CABINET_DEPARTMENTS": "civrealm.civ_team.government.cabinet",
    "CabinetDepartment": "civrealm.civ_team.government.cabinet",
    "GovernmentCall": "civrealm.civ_team.government.cabinet",
    "GovernmentPlan": "civrealm.civ_team.government.cabinet",
    "GovernmentContextSlice": "civrealm.civ_team.government.context_splitter",
    "context_for_recipient": "civrealm.civ_team.government.context_splitter",
    "split_context_for_plan": "civrealm.civ_team.government.context_splitter",
    "GovernmentLeaderOrchestrator": "civrealm.civ_team.government.orchestrator",
    "build_government_plan": "civrealm.civ_team.government.orchestrator",
    "AgentDelegationPlan": "civrealm.civ_team.government.delegation",
    "DelegationDecision": "civrealm.civ_team.government.delegation",
    "choose_subagents_for_agent": "civrealm.civ_team.government.delegation",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
