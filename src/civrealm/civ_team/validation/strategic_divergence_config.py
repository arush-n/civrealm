"""Configuration models for strategic divergence live benchmarks."""
from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Mapping

from pydantic import BaseModel, ConfigDict, Field


class StrategicVariant(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    goal: Dict[str, Any]
    expected_agenda: str = ""
    expected_doctrine: str = ""
    expected_task_agents: list[str] = Field(default_factory=list)


class StrategicVariantResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    goal: Dict[str, Any]
    expected_agenda: str = ""
    expected_doctrine: str = ""
    expected_task_agents: list[str] = Field(default_factory=list)
    ok: bool
    errors: list[str] = Field(default_factory=list)
    turn_end: int | None = None
    own_city_count: int = 0
    own_unit_count: int = 0
    agenda: str = ""
    doctrine: str = ""
    task_agents: list[str] = Field(default_factory=list)
    council_executor_roles: list[str] = Field(default_factory=list)
    source_totals: Dict[str, float] = Field(default_factory=dict)
    role_totals: Dict[str, float] = Field(default_factory=dict)
    report_path: str = ""
    trace_path: str = ""
    growth_trace_path: str = ""
    llm_only_log_path: str = ""


class StrategicDivergenceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = "civteam.strategic_divergence_benchmark.v1"
    ok: bool
    mode: str
    seed: int
    max_turns: int
    max_steps: int
    min_expansion_city_count: int = 2
    city_gate_turn: int = 20
    role_divergence_gate_turn: int = 20
    variants: list[StrategicVariantResult]
    findings: list[str] = Field(default_factory=list)


def default_variants() -> list[StrategicVariant]:
    return [
        StrategicVariant(
            name="expansion",
            expected_agenda="interior",
            expected_doctrine="expansion",
            expected_task_agents=["settlement_executor", "city_growth_executor"],
            goal={
                "expansion": 0.85,
                "military": 0.05,
                "tech": 0.05,
                "diplomacy": 0.05,
                "tech_focus": ["Pottery", "The Wheel", "Currency"],
                "build_focus": ["Settlers", "Workers", "Granary"],
                "notes": "fixed benchmark persona: frontier expansion",
            },
        ),
        StrategicVariant(
            name="military",
            expected_agenda="defense",
            expected_doctrine="military",
            expected_task_agents=["field_defense_executor", "city_defense_executor"],
            goal={
                "expansion": 0.05,
                "military": 0.85,
                "tech": 0.05,
                "diplomacy": 0.05,
                "tech_focus": ["Bronze Working", "Warrior Code"],
                "build_focus": ["Warriors", "Barracks", "Walls"],
                "notes": "fixed benchmark persona: defensive mobilization",
            },
        ),
    ]


def live_args_for_variant(*,
                          mode: str,
                          seed: int,
                          variant: StrategicVariant,
                          index: int,
                          max_turns: int,
                          max_steps: int,
                          civs: int,
                          out_dir: str,
                          prefix: str) -> argparse.Namespace:
    stem = f"{prefix}_{variant.name}_seed{seed}_{max_turns}t"
    base = Path(out_dir)
    return argparse.Namespace(
        mode=mode,
        civs=civs,
        maxplayers=10,
        max_turns=max_turns,
        max_steps=max_steps,
        client_port=None,
        username=f"civteamdiv{index}",
        seed=seed,
        print_every=25,
        server_timeout=45,
        begin_turn_timeout=60,
        wait_for_timeout=60,
        model_action_only=False,
        fail_on_silent_fallback=True,
        source_policy="prefer_model",
        llm_every_step=False,
        sync_strategist=True,
        strategist_replan_every=None,
        strategist_turn_cache=False,
        llm_turn_cache=True,
        allow_action_source=None,
        trace_out=str(base / f"{stem}.jsonl"),
        growth_trace_out=str(base / f"{stem}_steps.jsonl"),
        thought_log_out=None,
        llm_only_log_out=str(base / f"{stem}_llm_only.jsonl"),
        print_thoughts=False,
        out=str(base / f"{stem}.json"),
    )


@contextmanager
def fixed_goal_env(goal: Mapping[str, Any]):
    previous = os.environ.get("CIVTEAM_FIXED_GOAL_JSON")
    os.environ["CIVTEAM_FIXED_GOAL_JSON"] = json.dumps(dict(goal))
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("CIVTEAM_FIXED_GOAL_JSON", None)
        else:
            os.environ["CIVTEAM_FIXED_GOAL_JSON"] = previous
