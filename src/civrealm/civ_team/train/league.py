"""League self-play: evaluate CivTeam variants against each other.

Each variant is a factory that returns a CivTeam. The league runs round-robin
matches on the full game, tracks win rate + score delta, and returns rankings.
Use this to find which strategist / role-policy combination is dominant.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import civrealm  # noqa: F401
import gymnasium

from civrealm.envs.freeciv_wrapper import LLMWrapper
from civrealm.configs import fc_args
from civrealm.civ_team import CivTeam
from civrealm.civ_team.benchmarks.metrics import TeamMetrics


@dataclass
class MatchResult:
    variant_a: str
    variant_b: str
    score_a: float
    score_b: float
    winner: str

    def to_dict(self):
        return {"a": self.variant_a, "b": self.variant_b,
                "score_a": self.score_a, "score_b": self.score_b,
                "winner": self.winner}


@dataclass
class LeagueConfig:
    variants: Dict[str, Callable[[], CivTeam]] = field(default_factory=dict)
    rounds: int = 2
    max_steps: int = 4096
    client_port_start: int = 6000


def _run_match(a_name, a_factory, b_name, b_factory,
               client_port: int, max_steps: int) -> MatchResult:
    """Plays one game with variant A in the controlled civ.

    Note: FreecivBase-v0 runs one agent-controlled civ per process; true
    head-to-head is done by running two envs on different ports and comparing
    scores. This helper runs one env per variant and scores independently.
    """
    def play(factory: Callable[[], CivTeam]) -> float:
        env = gymnasium.make("civrealm/FreecivBase-v0")
        env = LLMWrapper(env)
        team = factory()
        obs, info = env.reset(client_port=client_port)
        m = TeamMetrics()
        try:
            for _ in range(max_steps):
                action = team.act(obs, info)
                obs, reward, terminated, truncated, info = env.step(action)
                m.cumulative_reward += float(reward)
                m.update_from_info(info, obs)
                if terminated or truncated:
                    break
        finally:
            env.close()
        return m.cumulative_reward

    a_score = play(a_factory)
    b_score = play(b_factory)
    winner = a_name if a_score > b_score else (b_name if b_score > a_score else "draw")
    return MatchResult(a_name, b_name, a_score, b_score, winner)


def run_league(cfg: LeagueConfig) -> Tuple[List[MatchResult], Dict[str, Dict[str, float]]]:
    results: List[MatchResult] = []
    for a, b in itertools.combinations(cfg.variants.keys(), 2):
        for r in range(cfg.rounds):
            port = cfg.client_port_start + r
            res = _run_match(a, cfg.variants[a], b, cfg.variants[b], port, cfg.max_steps)
            results.append(res)

    # Aggregate standings.
    stand: Dict[str, Dict[str, float]] = {
        v: {"wins": 0, "losses": 0, "draws": 0, "score": 0.0} for v in cfg.variants
    }
    for res in results:
        for name, score in ((res.variant_a, res.score_a), (res.variant_b, res.score_b)):
            stand[name]["score"] += score
        if res.winner == "draw":
            stand[res.variant_a]["draws"] += 1
            stand[res.variant_b]["draws"] += 1
        else:
            loser = res.variant_b if res.winner == res.variant_a else res.variant_a
            stand[res.winner]["wins"] += 1
            stand[loser]["losses"] += 1
    return results, stand
