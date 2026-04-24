"""Predefined benchmark scenarios.

Each scenario is a dict of CivTeam kwargs. The suite instantiates teams from
these and runs N episodes per scenario.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


@dataclass
class Scenario:
    name: str
    description: str
    make_team: Callable[[], Any]  # returns a CivTeam
    max_steps: int = 4096


def _heuristic_team():
    from civrealm.civ_team import CivTeam
    return CivTeam()


def _ollama_strategist_team():
    from civrealm.civ_team import CivTeam
    from civrealm.civ_team.llm import OllamaStrategist, AsyncStrategist
    return CivTeam(strategist_llm=AsyncStrategist(OllamaStrategist()))


def _ollama_full_team():
    from civrealm.civ_team import CivTeam
    from civrealm.civ_team.llm import (
        OllamaStrategist, OllamaDiplomat, OllamaScienceAdvisor,
        AsyncStrategist, OllamaCritic,
    )
    from civrealm.civ_team.coord import LearnedArbiter
    return CivTeam(
        strategist_llm=AsyncStrategist(OllamaStrategist()),
        diplomat_llm=OllamaDiplomat(),
        science_llm=OllamaScienceAdvisor(),
        arbiter=LearnedArbiter(),
        critic=OllamaCritic(),
    )


def _nn_governor_team():
    from civrealm.civ_team import CivTeam
    from civrealm.civ_team.nn import SharedEncoder, GovernorPolicy
    enc = SharedEncoder()
    gov = GovernorPolicy(enc)
    return CivTeam(governor_policy=gov)


def _hybrid_team():
    from civrealm.civ_team import CivTeam
    from civrealm.civ_team.llm import (
        OllamaStrategist, OllamaDiplomat, AsyncStrategist,
    )
    from civrealm.civ_team.nn import SharedEncoder, GovernorPolicy, MilitaryPolicy
    enc = SharedEncoder()
    return CivTeam(
        strategist_llm=AsyncStrategist(OllamaStrategist()),
        diplomat_llm=OllamaDiplomat(),
        governor_policy=GovernorPolicy(enc),
        military_policy=MilitaryPolicy(enc),
    )


def _trained_team(ckpt_dir: Optional[str] = None):
    """Load GoalConditionedPolicy checkpoints; fall back to untrained if missing."""
    from pathlib import Path
    import torch
    from civrealm.civ_team import CivTeam
    from civrealm.civ_team.llm import OllamaStrategist, AsyncStrategist
    from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy

    def _load(name: str):
        pol = GoalConditionedPolicy()
        if ckpt_dir:
            path = Path(ckpt_dir) / f"{name}.pt"
            if path.exists():
                try:
                    pol.load_state_dict(torch.load(path, map_location="cpu"))
                except Exception:
                    pass
        return pol

    return CivTeam(
        strategist_llm=AsyncStrategist(OllamaStrategist()),
        military_policy=_load("military"),
        engineer_policy=_load("engineer"),
        governor_policy=_load("governor"),
    )


SCENARIOS: Dict[str, Scenario] = {
    "heuristic":         Scenario("heuristic",
                                  "All-heuristic baseline (no LLM, no NN).",
                                  _heuristic_team),
    "ollama_strategist": Scenario("ollama_strategist",
                                  "Heuristic team + async Ollama strategist.",
                                  _ollama_strategist_team),
    "ollama_full":       Scenario("ollama_full",
                                  "Async strategist + diplomat + science + learned arbiter + critic.",
                                  _ollama_full_team),
    "nn_governor":       Scenario("nn_governor",
                                  "Heuristic team + NN governor (untrained).",
                                  _nn_governor_team),
    "hybrid":            Scenario("hybrid",
                                  "Async Ollama strategist/diplomat + NN governor + NN military.",
                                  _hybrid_team),
    "trained":           Scenario("trained",
                                  "Goal-conditioned trained policies (loads ckpts/civ_team/*.pt if present).",
                                  lambda: _trained_team("ckpts/civ_team")),
}
