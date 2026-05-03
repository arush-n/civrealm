"""Focused LLM-layer probes for controlled Freeciv-shaped scenarios.

These probes do not claim gameplay strength. They isolate whether the LLM
prompt, advisor routing, grounding, and tensor task pressure react correctly to
specific state patterns before we spend Docker/LLM compute on long runs.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from civrealm.civ_team import CivTeam
from civrealm.civ_team.architecture.agent_design import AGENT_DESIGN_SPECS
from civrealm.civ_team.llm.budget import every_step_budget_config
from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig
from civrealm.civ_team.llm.strategist_adapter import OllamaStrategist


PROMPT_TOKENS = (
    "decision_context",
    "manual_grounding",
    "tensor_task_board",
    "territory_plan",
    "city_health_plan",
    "subagent_reports",
)


@dataclass(frozen=True)
class LLMProbeScenario:
    name: str
    expected_domain: str
    observation: Dict[str, Any]
    info: Dict[str, Any]
    raw_response: Dict[str, Any]


class LLMProbeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario: str
    expected_domain: str
    action: List[Any] | None
    raw_response: Dict[str, Any]
    raw_attempts: List[Dict[str, Any]] = Field(default_factory=list)
    effective_goal: Dict[str, Any]
    llm_outputs: List[Dict[str, Any]] = Field(default_factory=list)
    prompt_checks: Dict[str, bool]
    selected_subagents: List[str] = Field(default_factory=list)
    task_agents: List[str] = Field(default_factory=list)
    task_categories: List[str] = Field(default_factory=list)
    visible_player_ids: List[int] = Field(default_factory=list)
    metrics: Dict[str, float] = Field(default_factory=dict)
    tuning_findings: List[str] = Field(default_factory=list)
    prompt_excerpt: str = ""


class LLMProbeReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = "civteam.llm_layer_probe.v1"
    ok: bool
    live_model: bool = False
    model: str | None = None
    results: List[LLMProbeResult]
    findings: List[str] = Field(default_factory=list)


class ScriptedJSONClient:
    """Tiny deterministic client that records prompts and returns one response."""

    def __init__(self, response: Mapping[str, Any]):
        self.response = dict(response)
        self.messages: List[List[Dict[str, str]]] = []

    def chat_json(self, messages: List[Dict[str, str]], **_kwargs) -> Dict[str, Any]:
        self.messages.append(list(messages))
        return dict(self.response)


class RecordingOllamaClient:
    """Ollama client wrapper that records prompts and parsed JSON responses."""

    def __init__(self, config: OllamaConfig):
        self.inner = OllamaClient(config)
        self.messages: List[List[Dict[str, str]]] = []
        self.responses: List[Dict[str, Any]] = []

    def chat_json(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        self.messages.append(list(messages))
        data = self.inner.chat_json(messages, **kwargs)
        parsed = dict(data if isinstance(data, Mapping) else {})
        self.responses.append(parsed)
        return parsed


def run_llm_layer_probe(
    scenarios: Sequence[LLMProbeScenario] | None = None,
    *,
    live_model: bool = False,
    model: str | None = None,
    timeout: float = 60.0,
) -> LLMProbeReport:
    results = [
        _run_one(
            scenario,
            live_model=live_model,
            model=model,
            timeout=timeout,
        )
        for scenario in (scenarios or default_scenarios())
    ]
    findings = [
        f"{result.scenario}:{finding}"
        for result in results
        for finding in result.tuning_findings
    ]
    blocking = [finding for finding in findings if _is_blocking_finding(finding)]
    return LLMProbeReport(
        ok=not blocking,
        live_model=live_model,
        model=model if live_model else None,
        results=results,
        findings=findings,
    )


def default_scenarios() -> List[LLMProbeScenario]:
    return [
        LLMProbeScenario(
            name="early_expansion_vs_diplomacy_drift",
            expected_domain="expansion",
            raw_response={
                "expansion": 0.05,
                "military": 0.05,
                "tech": 0.10,
                "diplomacy": 0.80,
                "primary_rival": None,
                "stance": {},
                "tech_focus": ["legal_treaty"],
                "build_focus": ["territory"],
                "notes": "seek legitimacy before settlement",
            },
            observation={
                "city": {11: {"owner": 0, "size": 2}},
                "unit": {101: {"owner": 0, "type_rule_name": "Settlers"}},
            },
            info={
                "turn": 2,
                "my_player_id": 0,
                "available_actions": {
                    "unit": {101: {"build city": True, "move North": True}},
                    "city": {11: {"produce Settlers": True, "produce Granary": True}},
                },
            },
        ),
        LLMProbeScenario(
            name="visible_threat_requires_defense",
            expected_domain="military",
            raw_response={
                "expansion": 0.70,
                "military": 0.05,
                "tech": 0.15,
                "diplomacy": 0.10,
                "primary_rival": 2,
                "stance": {"2": "hostile"},
                "tech_focus": ["Currency"],
                "build_focus": ["Settlers"],
                "notes": "keep expanding despite border danger",
            },
            observation={
                "city": {11: {"owner": 0, "size": 2}},
                "unit": {101: {"owner": 0, "type_rule_name": "Warriors"}},
                "others_unit": {
                    201: {"owner": 2, "type_rule_name": "Warriors"},
                    202: {"owner": 2, "type_rule_name": "Warriors"},
                    203: {"owner": 2, "type_rule_name": "Warriors"},
                },
                "others_player": {2: {"player_id": 2, "diplomatic_state": "war"}},
            },
            info={
                "turn": 6,
                "my_player_id": 0,
                "available_actions": {
                    "unit": {101: {"fortify": True, "move North": True}},
                    "city": {11: {"produce Warriors": True, "produce Settlers": True}},
                },
            },
        ),
    ]


def _run_one(scenario: LLMProbeScenario,
             *,
             live_model: bool,
             model: str | None,
             timeout: float) -> LLMProbeResult:
    if live_model:
        client = RecordingOllamaClient(OllamaConfig(
            model=model or "qwen3.5:0.8b",
            temperature=0.1,
            num_ctx=4096,
            timeout=timeout,
            keep_alive="0s",
        ))
    else:
        client = ScriptedJSONClient(scenario.raw_response)
    team = CivTeam(
        strategist_llm=OllamaStrategist(
            client=client,
            budget_config=every_step_budget_config(max_calls_per_step=16),
        ),
        strategist_replan_every=0,
        civ_id=0,
    )
    action = team.act(scenario.observation, scenario.info)
    snapshot = team.snapshot()
    prompt = _best_context_prompt(client.messages)
    raw_attempts = (
        [dict(row) for row in client.responses]
        if isinstance(client, RecordingOllamaClient) and client.responses
        else [dict(scenario.raw_response)]
    )
    raw_response = dict(raw_attempts[-1])
    task_board = snapshot.get("tensor_task_board") or {}
    tasks = [task for task in task_board.get("tasks", []) if isinstance(task, Mapping)]
    result = LLMProbeResult(
        scenario=scenario.name,
        expected_domain=scenario.expected_domain,
        action=list(action) if action is not None else None,
        raw_response=raw_response,
        raw_attempts=raw_attempts,
        effective_goal=dict(snapshot.get("goals") or {}),
        llm_outputs=[dict(row) for row in snapshot.get("llm_outputs") or []],
        prompt_checks={token: token in prompt for token in PROMPT_TOKENS},
        selected_subagents=_selected_subagents(snapshot),
        task_agents=sorted({str(task.get("tensor_agent")) for task in tasks}),
        task_categories=sorted({
            str(category)
            for task in tasks
            for category in (task.get("expected_action_categories") or [])
        }),
        visible_player_ids=_visible_player_ids(scenario.observation, scenario.info),
        metrics=_float_metrics(snapshot.get("metrics") or {}),
        tuning_findings=[],
        prompt_excerpt=prompt[:2400],
    )
    result.tuning_findings.extend(_tuning_findings(result))
    return result


def _tuning_findings(result: LLMProbeResult) -> List[str]:
    findings: List[str] = []
    goal = result.effective_goal
    raw = result.raw_response
    expected = result.expected_domain
    if not all(result.prompt_checks.values()):
        missing = [key for key, ok in result.prompt_checks.items() if not ok]
        findings.append("prompt_missing:" + ",".join(missing))
    if not result.selected_subagents:
        findings.append("no_subagents_selected")
    attempts = result.raw_attempts or [raw]
    for index, attempt in enumerate(attempts):
        prefix = (
            f"raw_attempt_{index + 1}."
            if len(attempts) > 1 and index < len(attempts) - 1
            else ""
        )
        findings.extend(
            prefix + finding
            for finding in _raw_quality_findings(
                attempt,
                result.visible_player_ids,
                expected,
            )
        )
    if expected in {"expansion", "military", "tech", "diplomacy"}:
        raw_expected = _num(raw, expected)
        final_expected = _num(goal, expected)
        final_max = max(_num(goal, key) for key in ("expansion", "military", "tech", "diplomacy"))
        if final_expected + 1e-6 < final_max:
            findings.append(f"final_goal_not_{expected}")
        if raw_expected < 0.20 and final_expected >= 0.35:
            findings.append(f"raw_{expected}_underweighted_but_grounded")
    if expected == "expansion" and not {
        "settlement_executor",
        "city_growth_executor",
    }.intersection(result.task_agents):
        findings.append("missing_expansion_tensor_tasks")
    if expected == "military" and not {
        "field_defense_executor",
        "city_defense_executor",
    }.intersection(result.task_agents):
        findings.append("missing_defense_tensor_tasks")
    return findings


def _raw_quality_findings(raw: Mapping[str, Any],
                          visible_player_ids: Sequence[int],
                          expected: str) -> List[str]:
    findings: List[str] = []
    raw_weight_sum = sum(_num(raw, key) for key in ("expansion", "military", "tech", "diplomacy"))
    if raw_weight_sum <= 1e-9:
        findings.append("raw_zero_goal_weights")
    elif not 0.65 <= raw_weight_sum <= 1.35:
        findings.append(f"raw_goal_weights_bad_sum:{raw_weight_sum:.2f}")
    invalid_stance_keys = _invalid_stance_keys(raw)
    if invalid_stance_keys:
        findings.append(
            "raw_invalid_stance_keys:" + ",".join(invalid_stance_keys)
        )
    invented_stances = _invented_stance_players(raw, visible_player_ids)
    if invented_stances:
        findings.append(
            "raw_invented_stance_players:" + ",".join(str(pid) for pid in invented_stances)
        )
    invented_rival = _invented_primary_rival(raw, visible_player_ids)
    if invented_rival is not None:
        findings.append(f"raw_invented_primary_rival:{invented_rival}")
    focus_leaks = _agent_name_focus_leaks(raw)
    if focus_leaks:
        findings.append("raw_focus_contains_agent_names:" + ",".join(focus_leaks))
    abstract_focus = _abstract_focus_terms(raw)
    if abstract_focus:
        findings.append("raw_focus_contains_abstract_terms:" + ",".join(abstract_focus))
    if len(str(raw.get("notes") or "")) > 200:
        findings.append("raw_notes_too_long")
    if _notes_contradict_weights(raw, expected):
        findings.append("raw_notes_contradict_goal_weights")
    return findings


def _is_blocking_finding(finding: str) -> bool:
    code = finding.split(":", 1)[-1]
    return code.startswith((
        "prompt_missing",
        "no_subagents_selected",
        "final_goal_not",
        "missing_expansion_tensor_tasks",
        "missing_defense_tensor_tasks",
    ))


def _latest_user_prompt(messages: Sequence[Sequence[Mapping[str, str]]]) -> str:
    if not messages:
        return ""
    for message in reversed(messages[-1]):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def _best_context_prompt(messages: Sequence[Sequence[Mapping[str, str]]]) -> str:
    """Return the original rich context prompt, not a later compact repair prompt."""

    prompts: List[str] = []
    for batch in messages:
        for message in batch:
            if message.get("role") == "user":
                prompts.append(str(message.get("content") or ""))
    if not prompts:
        return ""
    return max(prompts, key=lambda text: sum(token in text for token in PROMPT_TOKENS))


def _selected_subagents(snapshot: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    for row in (snapshot.get("government_delegations") or {}).values():
        if not isinstance(row, Mapping):
            continue
        for name in row.get("selected_subagents") or []:
            if str(name) not in out:
                out.append(str(name))
    return out


def _float_metrics(metrics: Mapping[str, Any]) -> Dict[str, float]:
    return {str(key): _num(metrics, key) for key in metrics}


def _visible_player_ids(observation: Mapping[str, Any], info: Mapping[str, Any]) -> List[int]:
    ids: set[int] = set()
    my_player_id = _coerce_int(info.get("my_player_id"))
    for section_name in ("others_player", "player", "dipl"):
        section = observation.get(section_name)
        if isinstance(section, Mapping):
            for key, value in section.items():
                player_id = _coerce_int(
                    value.get("player_id", key) if isinstance(value, Mapping) else key
                )
                if player_id is not None and player_id != my_player_id:
                    ids.add(player_id)
    for section_name in ("others_unit", "others_city"):
        section = observation.get(section_name)
        if isinstance(section, Mapping):
            for value in section.values():
                if not isinstance(value, Mapping):
                    continue
                player_id = _coerce_int(value.get("owner", value.get("player_id")))
                if player_id is not None and player_id != my_player_id:
                    ids.add(player_id)
    return sorted(ids)


def _invented_stance_players(raw: Mapping[str, Any], visible_player_ids: Sequence[int]) -> List[int]:
    stance = raw.get("stance")
    if not isinstance(stance, Mapping):
        return []
    visible = set(int(pid) for pid in visible_player_ids)
    invented: List[int] = []
    for key in stance:
        player_id = _coerce_int(key)
        if player_id is not None and player_id not in visible:
            invented.append(player_id)
    return sorted(invented)


def _invalid_stance_keys(raw: Mapping[str, Any]) -> List[str]:
    stance = raw.get("stance")
    if not isinstance(stance, Mapping):
        return []
    return sorted(str(key) for key in stance if _coerce_int(key) is None)


def _invented_primary_rival(raw: Mapping[str, Any], visible_player_ids: Sequence[int]) -> int | None:
    player_id = _coerce_int(raw.get("primary_rival"))
    if player_id is None:
        return None
    return player_id if player_id not in set(int(pid) for pid in visible_player_ids) else None


def _agent_name_focus_leaks(raw: Mapping[str, Any]) -> List[str]:
    agent_names = {name.lower() for name in AGENT_DESIGN_SPECS}
    leaks: List[str] = []
    for field_name in ("tech_focus", "build_focus"):
        values = raw.get(field_name)
        if not isinstance(values, list):
            continue
        for value in values:
            text = str(value).strip().lower()
            if text in agent_names or text.endswith(("_planner", "_executor", "_manager")):
                leaks.append(f"{field_name}={text}")
    return sorted(set(leaks))


def _abstract_focus_terms(raw: Mapping[str, Any]) -> List[str]:
    leaks: List[str] = []
    for field_name in ("tech_focus", "build_focus"):
        values = raw.get(field_name)
        if not isinstance(values, list):
            continue
        for value in values:
            text = str(value).strip().lower()
            if text in _ABSTRACT_FOCUS_TERMS:
                leaks.append(f"{field_name}={text}")
    return sorted(set(leaks))


def _notes_contradict_weights(raw: Mapping[str, Any], expected: str) -> bool:
    notes = str(raw.get("notes") or "").lower()
    if not notes:
        return False
    raw_expected = _num(raw, expected)
    mentions_expected = expected in notes or any(
        word in notes
        for word in _DOMAIN_WORDS.get(expected, ())
    )
    negates_expected = f"no {expected}" in notes or f"not {expected}" in notes
    return raw_expected < 0.10 and mentions_expected and negates_expected


def _num(values: Mapping[str, Any], key: str) -> float:
    try:
        return float(values.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def _coerce_int(value: Any) -> int | None:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return None


_DOMAIN_WORDS = {
    "expansion": ("settlement", "settler", "city founding", "frontier"),
    "military": ("defense", "threat", "warrior", "fortify", "border"),
    "tech": ("research", "science", "technology"),
    "diplomacy": ("treaty", "foreign", "stance", "relations"),
}


_ABSTRACT_FOCUS_TERMS = {
    "advisor",
    "advisors",
    "agent",
    "agents",
    "department",
    "departments",
    "defense",
    "diplomacy",
    "economy",
    "executor",
    "executors",
    "expansion",
    "foreign_affairs",
    "government",
    "interior",
    "military",
    "operations",
    "science",
    "strategy",
    "strategist",
    "treasury",
}


def compact_probe_report(report: LLMProbeReport) -> Dict[str, Any]:
    """Return the LLM-facing proof surface without bulky metric counters."""

    return {
        "kind": report.kind + ".compact",
        "ok": report.ok,
        "live_model": report.live_model,
        "model": report.model,
        "findings": list(report.findings),
        "results": [
            {
                "scenario": result.scenario,
                "expected_domain": result.expected_domain,
                "action": result.action,
                "raw_response": result.raw_response,
                "raw_attempts": result.raw_attempts,
                "effective_goal": result.effective_goal,
                "visible_player_ids": result.visible_player_ids,
                "selected_subagents": result.selected_subagents,
                "task_agents": result.task_agents,
                "tuning_findings": result.tuning_findings,
            }
            for result in report.results
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="traces/diagnostics/llm_layer_probe.json")
    parser.add_argument("--compact-out", default="")
    parser.add_argument("--live-ollama", action="store_true")
    parser.add_argument("--model", default="qwen3.5:0.8b")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    report = run_llm_layer_probe(
        live_model=args.live_ollama,
        model=args.model,
        timeout=args.timeout,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if args.compact_out:
        compact_out = Path(args.compact_out)
        compact_out.parent.mkdir(parents=True, exist_ok=True)
        compact_out.write_text(
            json.dumps(compact_probe_report(report), indent=2),
            encoding="utf-8",
        )
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
