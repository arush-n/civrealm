"""Causal probes for LLM goal intent reaching tensor task routing."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict, Field

from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.government.orchestrator import build_government_plan
from civrealm.civ_team.roles.base import RoleContext


class GoalVariantResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    goal: Dict[str, Any]
    agenda: str
    doctrine: str
    task_agents: List[str] = Field(default_factory=list)
    task_categories: List[str] = Field(default_factory=list)
    selected_departments: List[str] = Field(default_factory=list)


class GoalCausalityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = "civteam.goal_causality_probe.v1"
    ok: bool
    scenario: str
    invariant_legal_surface: bool
    results: List[GoalVariantResult]
    findings: List[str] = Field(default_factory=list)


def run_goal_causality_probe() -> GoalCausalityReport:
    """Run a controlled same-state probe across different high-level goals."""
    observation = _observation()
    info = _info()
    variants = [
        ("expansion", GoalVector(
            expansion_weight=0.85,
            military_weight=0.05,
            tech_weight=0.05,
            diplomacy_weight=0.05,
        )),
        ("military", GoalVector(
            expansion_weight=0.05,
            military_weight=0.85,
            tech_weight=0.05,
            diplomacy_weight=0.05,
        )),
        ("science", GoalVector(
            expansion_weight=0.05,
            military_weight=0.05,
            tech_weight=0.85,
            diplomacy_weight=0.05,
        )),
    ]
    results = [
        _run_variant(name, goal, observation, info)
        for name, goal in variants
    ]
    findings = _findings(results)
    return GoalCausalityReport(
        ok=not findings,
        scenario="same_state_different_llm_goal",
        invariant_legal_surface=True,
        results=results,
        findings=findings,
    )


def _run_variant(name: str,
                 goal: GoalVector,
                 observation: Dict[str, Any],
                 info: Dict[str, Any]) -> GoalVariantResult:
    bb = TeamBlackboard(civ_id=0)
    bb.goals = goal.normalized()
    ctx = RoleContext(
        observation=observation,
        info=info,
        blackboard=bb,
        already_planned_actors=set(),
    )
    plan = build_government_plan(ctx)
    tasks = list((bb.tensor_task_board or {}).get("tasks") or [])
    return GoalVariantResult(
        name=name,
        goal=bb.goals.as_dict(),
        agenda=str(plan.get("agenda") or ""),
        doctrine=str(plan.get("doctrine") or ""),
        task_agents=sorted({str(task.get("tensor_agent")) for task in tasks}),
        task_categories=sorted({
            str(category)
            for task in tasks
            for category in (task.get("expected_action_categories") or [])
        }),
        selected_departments=sorted({
            str(call.get("department"))
            for call in plan.get("calls") or []
            if isinstance(call, dict)
        }),
    )


def _findings(results: List[GoalVariantResult]) -> List[str]:
    by_name = {result.name: result for result in results}
    findings: List[str] = []
    expansion = by_name.get("expansion")
    military = by_name.get("military")
    science = by_name.get("science")
    if expansion and "settlement_executor" not in expansion.task_agents:
        findings.append("expansion_goal_missing_settlement_executor")
    if expansion and "city_growth_executor" not in expansion.task_agents:
        findings.append("expansion_goal_missing_city_growth_executor")
    if military and "field_defense_executor" not in military.task_agents:
        findings.append("military_goal_missing_field_defense_executor")
    if military and "city_defense_executor" not in military.task_agents:
        findings.append("military_goal_missing_city_defense_executor")
    if science and "city_economy_executor" not in science.task_agents:
        findings.append("science_goal_missing_city_economy_executor")
    if expansion and military and expansion.task_agents == military.task_agents:
        findings.append("expansion_and_military_goals_route_identically")
    if military and science and military.task_agents == science.task_agents:
        findings.append("military_and_science_goals_route_identically")
    return findings


def _observation() -> Dict[str, Any]:
    return {
        "city": {
            11: {"owner": 0, "size": 3},
            12: {"owner": 0, "size": 2},
            13: {"owner": 0, "size": 1},
        },
        "unit": {7: {"owner": 0, "type_name": "Warriors"}},
        "player": {0: {"player_id": 0, "gold": 50}},
    }


def _info() -> Dict[str, Any]:
    return {
        "turn": 18,
        "my_player_id": 0,
        "available_actions": {
            "city": {11: {"produce Settlers": True, "produce Warriors": True}},
            "unit": {7: {"fortify": True, "move North": True}},
            "tech": {"cur_player": {"research Currency": True}},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="traces/diagnostics/goal_causality_probe.json",
    )
    args = parser.parse_args()
    report = run_goal_causality_probe()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
