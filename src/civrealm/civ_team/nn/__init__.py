"""Custom PyTorch NN role policies.

Design:
  SharedEncoder  -> produces a civ-level embedding from info/llm_info features.
  RolePolicyHead -> per-role MLP that takes the embedding + legal action list
                    and outputs a distribution over legal actions.

All role policies act on the *string action list* exposed by the env
(info['available_actions']), using a string->id mapping built at init time.
This keeps training simple and lets us swap in richer tensor action spaces
later without changing the CivTeam glue.
"""
from civrealm.civ_team.nn.encoder import SharedEncoder, encode_state
from civrealm.civ_team.nn.policies import (
    RolePolicyHead,
    MilitaryPolicy,
    GovernorPolicy,
    EngineerPolicy,
    build_action_vocab,
)
from civrealm.civ_team.nn.command_policy import (
    CommandConditionedExecutorPolicy,
    RoleCommandPolicyAdapter,
)
from civrealm.civ_team.nn.communication import RoleMessageHead, read_comm_vector

__all__ = [
    "SharedEncoder",
    "encode_state",
    "RolePolicyHead",
    "MilitaryPolicy",
    "GovernorPolicy",
    "EngineerPolicy",
    "CommandConditionedExecutorPolicy",
    "RoleCommandPolicyAdapter",
    "RoleMessageHead",
    "read_comm_vector",
    "build_action_vocab",
]
