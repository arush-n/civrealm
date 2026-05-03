"""Per-civ multiagent team with Ollama LLM + custom PyTorch NN role policies.

Design (see docs/advanced_materials/civ_team_architecture.md):
  Strategist (LLM, Ollama)  -> GoalVector every N turns
  Diplomat   (LLM, Ollama)  -> treaty / dipl decisions
  Military   (NN policy)    -> combat units
  Engineer   (NN policy)    -> settlers / workers / scouts
  Governor   (NN policy)    -> city production
  Science    (heuristic/LLM)-> tech tree
  Economy    (heuristic)    -> government form / tax
  Coordinator               -> routes obs/info to roles
  Arbiter                   -> picks single env-legal action per step

References: llm_agents/civrealm-llm-baseline, tensor_agents/civrealm-tensor-baseline.
"""
from civrealm.civ_team.blackboard import TeamBlackboard, GoalVector
from civrealm.civ_team.arbiter import Arbiter, Proposal
from civrealm.civ_team.architecture.agent_design import design_matrix, validate_agent_design
from civrealm.civ_team.architecture.handoff import HandoffLedger, HandoffPacket
from civrealm.civ_team.architecture.information_flow import InformationFlowBus, InformationSignal

__all__ = [
    "TeamBlackboard",
    "GoalVector",
    "Arbiter",
    "Proposal",
    "design_matrix",
    "validate_agent_design",
    "HandoffLedger",
    "HandoffPacket",
    "InformationFlowBus",
    "InformationSignal",
    "Coordinator",
    "CivTeam",
]


def __getattr__(name):
    if name == "CivTeam":
        from civrealm.civ_team.civ_team import CivTeam
        return CivTeam
    if name == "Coordinator":
        from civrealm.civ_team.coordinator import Coordinator
        return Coordinator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
