"""Benchmark suite: runs scenarios over N seeds, writes a JSON report."""
from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import civrealm  # noqa: F401
import gymnasium

from civrealm.configs import fc_args
from civrealm.envs.freeciv_wrapper import LLMWrapper
from civrealm.freeciv.utils.freeciv_logging import fc_logger

from civrealm.civ_team.benchmarks.metrics import TeamMetrics, aggregate
from civrealm.civ_team.benchmarks.scenarios import SCENARIOS, Scenario


@dataclass
class BenchmarkResult:
    scenario: str
    episodes: List[Dict[str, Any]] = field(default_factory=list)
    aggregate: Dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    error: Optional[str] = None


def _run_one_episode(scenario: Scenario, client_port: int, seed: Optional[int]) -> TeamMetrics:
    env = gymnasium.make("civrealm/FreecivBase-v0")
    env = LLMWrapper(env)
    team = scenario.make_team()
    m = TeamMetrics()
    try:
        obs, info = env.reset(client_port=client_port)
        m.update_from_info(info, obs)
        for _ in range(scenario.max_steps):
            action = team.act(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            m.steps += 1
            m.cumulative_reward += float(reward)
            m.update_from_info(info, obs)
            if terminated or truncated:
                m.terminated = bool(terminated)
                m.truncated = bool(truncated)
                break
        try:
            m.note_team_snapshot(team.snapshot())
        except Exception:
            pass
    finally:
        try:
            env.close()
        except Exception:
            pass
    return m


def run_benchmark(scenario_names: Optional[List[str]] = None,
                  episodes: int = 3,
                  out_path: Optional[str] = None,
                  client_port: Optional[int] = None,
                  stop_on_error: bool = False) -> Dict[str, BenchmarkResult]:
    names = scenario_names or list(SCENARIOS.keys())
    port = client_port if client_port is not None else fc_args["client_port"]
    results: Dict[str, BenchmarkResult] = {}

    for name in names:
        scen = SCENARIOS.get(name)
        if scen is None:
            fc_logger.warning(f"unknown scenario {name}, skipping")
            continue
        res = BenchmarkResult(scenario=name)
        start = time.time()
        metrics_list: List[TeamMetrics] = []
        try:
            for ep in range(episodes):
                m = _run_one_episode(scen, client_port=port, seed=ep)
                metrics_list.append(m)
                res.episodes.append(m.to_dict())
                fc_logger.info(f"[{name}] ep {ep + 1}/{episodes}: "
                               f"turn={m.final_turn} cities={m.peak_cities} "
                               f"reward={m.cumulative_reward:.2f}")
        except Exception as exc:
            res.error = f"{exc!r}\n{traceback.format_exc()}"
            fc_logger.error(f"[{name}] errored: {exc!r}")
            if stop_on_error:
                break
        res.aggregate = aggregate(metrics_list)
        res.elapsed_sec = time.time() - start
        results[name] = res

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(
            {k: {"scenario": v.scenario,
                 "episodes": v.episodes,
                 "aggregate": v.aggregate,
                 "elapsed_sec": v.elapsed_sec,
                 "error": v.error}
             for k, v in results.items()},
            indent=2, default=str))
    return results
