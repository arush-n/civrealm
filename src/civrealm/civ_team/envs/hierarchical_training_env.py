"""Commanded role environments for hierarchical CivTeam training.

These wrappers freeze the "brain" side to a supplied command/GoalVector while
training one executor policy. This lets tensor agents learn to act as hands and
wheels under explicit LLM-style civilization orders.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.envs.role_env import RoleMinitaskEnv
from civrealm.civ_team.train.hierarchy import BrainCommand


class FixedCommandBrain:
    """Strategist-compatible adapter that always returns one command."""

    def __init__(self, command: BrainCommand | Dict[str, Any]):
        self.command = command

    def plan(self, _ctx) -> GoalVector:
        data = self.command.goal if isinstance(self.command, BrainCommand) else self.command
        return GoalVector(
            expansion_weight=_float(data.get("expansion", data.get("expansion_weight", 0.25)), 0.25),
            military_weight=_float(data.get("military", data.get("military_weight", 0.25)), 0.25),
            tech_weight=_float(data.get("tech", data.get("tech_weight", 0.25)), 0.25),
            diplomacy_weight=_float(data.get("diplomacy", data.get("diplomacy_weight", 0.25)), 0.25),
            primary_rival_player_id=data.get("primary_rival", data.get("primary_rival_player_id")),
            tech_focus=[str(x) for x in data.get("tech_focus", [])],
            build_focus=[str(x) for x in data.get("build_focus", [])],
            stance={int(k): str(v) for k, v in (data.get("stance") or {}).items()},
            notes=str(data.get("notes", "fixed training command")),
        ).normalized()


class CommandedRoleMinitaskEnv(RoleMinitaskEnv):
    """Role minitask env whose teammates follow a fixed brain command."""

    def __init__(self,
                 role: str,
                 minitask_type: str,
                 command: BrainCommand | Dict[str, Any],
                 level: str = "easy",
                 max_steps: int = 1024,
                 client_port: Optional[int] = None,
                 teammate_kwargs: Optional[Dict[str, Any]] = None):
        kwargs = dict(teammate_kwargs or {})
        kwargs.setdefault("strategist_llm", FixedCommandBrain(command))
        kwargs.setdefault("strategist_replan_every", 1)
        super().__init__(
            role=role,
            minitask_type=minitask_type,
            level=level,
            max_steps=max_steps,
            client_port=client_port,
            teammate_kwargs=kwargs,
        )
        self.command = command


def make_commanded_role_env(role: str,
                            minitask_type: str,
                            command: BrainCommand | Dict[str, Any],
                            **kwargs) -> CommandedRoleMinitaskEnv:
    return CommandedRoleMinitaskEnv(
        role=role,
        minitask_type=minitask_type,
        command=command,
        **kwargs,
    )


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
