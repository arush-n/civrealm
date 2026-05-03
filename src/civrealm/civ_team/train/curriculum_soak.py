"""Small curriculum builders and metric logging for PPO soak diagnostics."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Callable

from civrealm.civ_team.envs import Curriculum, CurriculumStage, MINIGAME_REGISTRY


def bounded_curriculum(
    curriculum: Curriculum,
    *,
    max_stages: int = 0,
    episodes: int = 0,
    max_steps: int = 0,
) -> Curriculum:
    """Return a bounded copy for short soak tests."""
    stages = list(curriculum.stages)
    if max_stages > 0:
        stages = stages[:max_stages]
    bounded = []
    for stage in stages:
        kwargs = {}
        if episodes > 0:
            kwargs["episodes"] = episodes
            kwargs["eval_window"] = min(stage.eval_window, episodes)
        if max_steps > 0:
            kwargs["max_steps"] = max_steps
        bounded.append(replace(stage, **kwargs))
    return Curriculum(stages=bounded)


def diagnostic_custom_curriculum(
    role: str,
    custom_minigame: str,
    *,
    episodes: int = 4,
    max_steps: int = 32,
) -> Curriculum:
    """Build a single-stage curriculum around a custom minigame id."""
    if custom_minigame not in MINIGAME_REGISTRY:
        known = ", ".join(sorted(MINIGAME_REGISTRY))
        raise KeyError(f"unknown custom minigame {custom_minigame!r}; known={known}")
    return Curriculum(stages=[
        CurriculumStage(
            name=f"{role}_{custom_minigame}",
            role=role,
            minitasks=[],
            custom=[custom_minigame],
            episodes=max(1, int(episodes)),
            max_steps=max(1, int(max_steps)),
            level="diagnostic",
            advance_threshold=0.0,
            eval_window=max(1, min(8, int(episodes))),
        ),
    ])


def jsonl_event_logger(path: str | Path) -> Callable[[dict], None]:
    """Create an event hook that appends compact JSONL metrics."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _log(metrics: dict) -> None:
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(metrics, default=str, sort_keys=True) + "\n")

    return _log
