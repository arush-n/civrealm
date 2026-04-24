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
from civrealm.civ_team.coordinator import Coordinator
from civrealm.civ_team.civ_team import CivTeam

__all__ = [
    "TeamBlackboard",
    "GoalVector",
    "Arbiter",
    "Proposal",
    "Coordinator",
    "CivTeam",
]
