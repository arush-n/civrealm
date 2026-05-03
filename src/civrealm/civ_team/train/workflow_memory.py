"""Episode-level memory for controlled CivTeam workflow learning."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from civrealm.civ_team.envs.civ_arena import STRATEGY_STYLES


@dataclass(frozen=True)
class WorkflowMemoryRecord:
    episode: int
    scenario_id: str
    controlled_civ: int
    chosen_style: str
    opponent_styles: Dict[int, str]
    score_delta: float
    sim_details: Dict[str, Any]
    memory_reads: List[Dict[str, Any]] = field(default_factory=list)
    reasoning_summary: Dict[str, Any] = field(default_factory=dict)
    memory_write: Dict[str, Any] = field(default_factory=dict)
    agent_memory: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorkflowEpisodicMemory:
    """Small contextual bandit memory over high-level LLM doctrines."""

    exploration: float = 0.75
    records: List[WorkflowMemoryRecord] = field(default_factory=list)
    decision_log: List[Dict[str, Any]] = field(default_factory=list)
    llm_memory: List[Dict[str, Any]] = field(default_factory=list)
    memory_processor: Any = None

    def choose_style(self,
                     observation: Mapping[str, Any],
                     *,
                     scenario_id: str,
                     controlled_civ: int = 0,
                     candidates: Sequence[str] = STRATEGY_STYLES) -> str:
        memory_reads = self.read_relevant_memories(
            observation,
            scenario_id=scenario_id,
            controlled_civ=controlled_civ,
        )
        scores = self.style_scores(
            observation,
            scenario_id=scenario_id,
            controlled_civ=controlled_civ,
            candidates=candidates,
        )
        choice = max(candidates, key=lambda style: scores[style])
        reasoning = _reasoning_summary(
            observation,
            scenario_id=scenario_id,
            choice=choice,
            scores=scores,
            memory_reads=memory_reads,
        )
        memory_write = {
            "key": f"decision:{scenario_id}:{controlled_civ}:{len(self.records)}",
            "writer": "workflow_llm_strategist",
            "type": "decision_reasoning",
            "scenario_id": scenario_id,
            "controlled_civ": controlled_civ,
            "choice": choice,
            "memory_read_ids": [m["id"] for m in memory_reads],
            "reasoning_summary": reasoning,
        }
        self.llm_memory.append(memory_write)
        self.decision_log.append({
            "episode": len(self.records),
            "scenario_id": scenario_id,
            "controlled_civ": controlled_civ,
            "choice": choice,
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "memory_records": len(self.records),
            "memory_reads": memory_reads,
            "reasoning_summary": reasoning,
            "memory_write": memory_write,
        })
        return choice

    def read_relevant_memories(self,
                               observation: Mapping[str, Any],
                               *,
                               scenario_id: str,
                               controlled_civ: int = 0,
                               limit: int = 5) -> List[Dict[str, Any]]:
        """Read compact prior reflections before choosing a doctrine."""
        rows = [
            _memory_read_row(record, observation)
            for record in self.records
            if record.scenario_id == scenario_id
            and record.controlled_civ == controlled_civ
        ]
        rows.sort(key=lambda row: (
            row["retrieval_score"],
            row["similarity"],
            row["salience"],
            row["score_delta"],
            row["episode"],
        ), reverse=True)
        return rows[:max(0, int(limit))]

    def style_scores(self,
                     observation: Mapping[str, Any],
                     *,
                     scenario_id: str,
                     controlled_civ: int = 0,
                     candidates: Sequence[str] = STRATEGY_STYLES) -> Dict[str, float]:
        relevant = [
            r for r in self.records
            if r.scenario_id == scenario_id and r.controlled_civ == controlled_civ
        ]
        total = max(len(relevant), 1)
        scores: Dict[str, float] = {}
        for style in candidates:
            played = [r.score_delta for r in relevant if r.chosen_style == style]
            prior = _contextual_prior(style, observation)
            if played:
                mean = sum(played) / len(played)
                memory = mean / 20.0
                uncertainty = self.exploration * math.sqrt(math.log(total + 1.0) / len(played))
            else:
                memory = 0.0
                uncertainty = self.exploration
            scores[style] = (
                prior + memory + uncertainty
                + _processor_persona_bias(self.memory_processor, style)
                + _agent_memory_bias(relevant, style)
            )
        return scores

    def record_episode(self,
                       *,
                       scenario_id: str,
                       controlled_civ: int,
                       chosen_style: str,
                       opponent_styles: Mapping[int, str],
                       score_delta: float,
                       sim_details: Mapping[str, Any],
                       memory_reads: Sequence[Mapping[str, Any]] = (),
                       reasoning_summary: Optional[Mapping[str, Any]] = None,
                       memory_write: Optional[Mapping[str, Any]] = None
                       ) -> WorkflowMemoryRecord:
        outcome_write = {
            "key": f"outcome:{scenario_id}:{controlled_civ}:{len(self.records)}",
            "writer": "workflow_llm_strategist",
            "type": "outcome_reflection",
            "scenario_id": scenario_id,
            "controlled_civ": controlled_civ,
            "chosen_style": chosen_style,
            "score_delta": float(score_delta),
            "lesson": _outcome_lesson(chosen_style, scenario_id, score_delta),
            "sim_detail_keys": sorted(str(k) for k in sim_details.keys()),
        }
        if memory_write:
            outcome_write["decision_memory_key"] = memory_write.get("key")
        agent_memory = self._process_agent_memory(
            scenario_id=scenario_id,
            episode=len(self.records),
            controlled_civ=controlled_civ,
            chosen_style=chosen_style,
            opponent_styles=opponent_styles,
            score_delta=score_delta,
            objective_id=(dict(sim_details).get("quest") or {}).get(
                "objective_id", "score_delta"
            ),
            sim_details=sim_details,
            memory_reads=memory_reads,
            reasoning_summary=reasoning_summary or {},
            memory_write=memory_write or outcome_write,
        )
        record = WorkflowMemoryRecord(
            episode=len(self.records),
            scenario_id=str(scenario_id),
            controlled_civ=int(controlled_civ),
            chosen_style=str(chosen_style),
            opponent_styles={int(k): str(v) for k, v in opponent_styles.items()},
            score_delta=float(score_delta),
            sim_details=dict(sim_details),
            memory_reads=[dict(row) for row in memory_reads],
            reasoning_summary=dict(reasoning_summary or {}),
            memory_write=dict(memory_write or outcome_write),
            agent_memory=agent_memory,
        )
        self.records.append(record)
        self.llm_memory.append(outcome_write)
        if agent_memory:
            self.llm_memory.append({
                "key": f"persona:{scenario_id}:{controlled_civ}:{record.episode}",
                "writer": "local_llm_memory_processor",
                **agent_memory,
            })
        return record

    def _process_agent_memory(self, **payload: Any) -> Dict[str, Any]:
        if self.memory_processor is None:
            return {}
        try:
            memory = self.memory_processor.process_episode(payload)
        except Exception as exc:
            memory = {"type": "persona_episode_memory", "source": f"error:{exc!r}"}
        return dict(memory or {})

    def best_observed_style(self, scenario_id: str,
                            controlled_civ: int = 0) -> Optional[str]:
        grouped: Dict[str, List[float]] = {}
        for record in self.records:
            if record.scenario_id != scenario_id or record.controlled_civ != controlled_civ:
                continue
            grouped.setdefault(record.chosen_style, []).append(record.score_delta)
        if not grouped:
            return None
        return max(grouped, key=lambda style: sum(grouped[style]) / len(grouped[style]))

    def snapshot(self) -> Dict[str, Any]:
        grouped: Dict[Tuple[str, str], List[float]] = {}
        for record in self.records:
            grouped.setdefault((record.scenario_id, record.chosen_style), []).append(
                record.score_delta
            )
        return {
            "records": [record.to_dict() for record in self.records],
            "decision_log": list(self.decision_log),
            "llm_memory": list(self.llm_memory),
            "summary": {
                f"{scenario}:{style}": {
                    "plays": len(values),
                    "mean_score_delta": sum(values) / len(values),
                }
                for (scenario, style), values in sorted(grouped.items())
            },
        }


def reflection_rows_from_memory(memory: WorkflowEpisodicMemory) -> List[Dict[str, Any]]:
    rows = []
    for record in memory.records:
        details = record.sim_details
        rows.append({
            "workflow_id": f"{record.scenario_id}:episode:{record.episode}",
            "backend": "arena_learning",
            "ok": True,
            "prompt_memory": {
                "task": "Choose a civilization doctrine using prior sim feedback.",
                "scenario_id": record.scenario_id,
                "controlled_civ": record.controlled_civ,
                "opponent_styles": record.opponent_styles,
                "chosen_style": record.chosen_style,
            },
            "memory_reads": list(record.memory_reads),
            "reasoning_summary": dict(record.reasoning_summary),
            "memory_write": dict(record.memory_write),
            "agent_memory": dict(record.agent_memory),
            "sim_details": details,
            "lesson": _episode_lesson(record),
            "tags": ["controlled_workflow", "reflection", "learning_over_time"],
        })
    return rows


def _episode_lesson(record: WorkflowMemoryRecord) -> str:
    outcome = "helped" if record.score_delta >= 0 else "hurt"
    return (
        f"In {record.scenario_id}, doctrine {record.chosen_style} {outcome} "
        f"relative score by {record.score_delta:.3f}. Reuse only when sim "
        "details match similar military, relation, economy, and role coverage."
    )


def _outcome_lesson(chosen_style: str, scenario_id: str, score_delta: float) -> str:
    outcome = "helped" if score_delta >= 0 else "hurt"
    return (
        f"In {scenario_id}, doctrine {chosen_style} {outcome} "
        f"relative score by {score_delta:.3f}."
    )


def _memory_read_row(record: WorkflowMemoryRecord,
                     observation: Mapping[str, Any]) -> Dict[str, Any]:
    agent_memory = dict(record.agent_memory or {})
    return {
        "id": f"{record.scenario_id}:episode:{record.episode}:{record.chosen_style}",
        "episode": record.episode,
        "chosen_style": record.chosen_style,
        "score_delta": record.score_delta,
        "similarity": round(_state_similarity(record.sim_details, observation), 4),
        "memory_kind": agent_memory.get("memory_kind", "chronicle"),
        "salience": _float(agent_memory.get("salience", 0.0)),
        "lesson": _episode_lesson(record),
        "agent_memory": agent_memory,
        "memory_text": agent_memory.get("memory_text", ""),
        "sim_digest": _sim_digest(record.sim_details),
        "retrieval_score": round(_retrieval_score(record, observation), 4),
    }


def _reasoning_summary(observation: Mapping[str, Any],
                       *,
                       scenario_id: str,
                       choice: str,
                       scores: Mapping[str, float],
                       memory_reads: Sequence[Mapping[str, Any]]
                       ) -> Dict[str, Any]:
    own = observation.get("self") or {}
    opponents = observation.get("opponents") or {}
    best_prior = max(memory_reads, key=lambda row: row["score_delta"], default=None)
    worst_prior = min(memory_reads, key=lambda row: row["score_delta"], default=None)
    return {
        "scenario_id": scenario_id,
        "choice": choice,
        "memory_read_count": len(memory_reads),
        "top_score": round(float(scores.get(choice, 0.0)), 4),
        "score_ranking": [
            style for style, _score in sorted(
                scores.items(),
                key=lambda item: item[1],
                reverse=True,
            )
        ],
        "state_facts": {
            "cities": own.get("cities"),
            "military": own.get("military"),
            "settlers": own.get("settlers"),
            "opponent_count": len(opponents),
        },
        "best_prior_memory": best_prior,
        "worst_prior_memory": worst_prior,
        "rationale": _rationale(choice, memory_reads, scores),
    }


def _rationale(choice: str,
               memory_reads: Sequence[Mapping[str, Any]],
               scores: Mapping[str, float]) -> str:
    if not memory_reads:
        return (
            f"No prior matching memory was available, so selected {choice} "
            "from contextual priors and exploration."
        )
    supporting = [
        row for row in memory_reads
        if row.get("chosen_style") == choice
    ]
    if supporting:
        mean = sum(float(row.get("score_delta", 0.0)) for row in supporting) / len(supporting)
        return (
            f"Selected {choice} because prior similar episodes for that "
            f"doctrine averaged score_delta={mean:.3f} and current score "
            f"ranked it at {float(scores.get(choice, 0.0)):.3f}."
        )
    avoided = min(memory_reads, key=lambda row: row.get("score_delta", 0.0))
    return (
        f"Selected {choice} after reading memory; avoided repeating "
        f"{avoided.get('chosen_style')} because its similar prior outcome was "
        f"score_delta={float(avoided.get('score_delta', 0.0)):.3f}."
    )


def _state_similarity(sim_details: Mapping[str, Any],
                      observation: Mapping[str, Any]) -> float:
    previous = sim_details.get("first_observation") or {}
    prev_self = previous.get("self") or {}
    now_self = observation.get("self") or {}
    prev_opponent = _strongest_opponent(previous.get("opponents") or {})
    now_opponent = _strongest_opponent(observation.get("opponents") or {})
    diffs = [
        abs(_float(prev_self.get("cities", 0.0)) - _float(now_self.get("cities", 0.0))) / 5.0,
        abs(_float(prev_self.get("military", 0.0)) - _float(now_self.get("military", 0.0))) / 10.0,
        abs(_float(prev_self.get("settlers", 0.0)) - _float(now_self.get("settlers", 0.0))) / 5.0,
        abs(_float(prev_opponent.get("military", 0.0)) - _float(now_opponent.get("military", 0.0))) / 10.0,
        abs(_float(prev_opponent.get("relation", 0.0)) - _float(now_opponent.get("relation", 0.0))) / 2.0,
    ]
    return max(0.0, 1.0 - sum(diffs) / len(diffs))


def _sim_digest(sim_details: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "relations": sim_details.get("relations", {}),
        "final_scores": sim_details.get("final_scores", {}),
        "event_counts": sim_details.get("event_counts", {}),
    }


def _contextual_prior(style: str, observation: Mapping[str, Any]) -> float:
    own = observation.get("self") or {}
    opponents = observation.get("opponents") or {}
    strongest = _strongest_opponent(opponents)
    own_military = _float(own.get("military", 0.0))
    enemy_military = _float(strongest.get("military", 0.0)) if strongest else 0.0
    relation = _float(strongest.get("relation", 0.0)) if strongest else 0.0
    settlers = _float(own.get("settlers", 0.0))
    cities = _float(own.get("cities", 0.0))
    score = 0.0
    if style == "balanced":
        score += 0.15
    elif style == "expansion":
        score += 0.25 if settlers > 0 or cities < 3 else -0.1
        score += -0.35 if enemy_military > own_military * 1.2 else 0.1
    elif style == "military":
        score += 0.35 if enemy_military >= own_military else 0.05
        score += 0.25 if relation < -0.2 else 0.0
    elif style == "science":
        score += 0.25 if cities >= 2 and relation >= -0.2 else 0.0
        score += -0.2 if enemy_military > own_military * 1.4 else 0.0
    elif style == "diplomacy":
        score += 0.25 if relation >= -0.2 else -0.25
        score += 0.1 if strongest else 0.0
    return score


def _agent_memory_bias(records: Sequence[WorkflowMemoryRecord], style: str) -> float:
    weighted = []
    for record in records:
        memory = record.agent_memory or {}
        bias = memory.get("style_bias") or {}
        if style in bias:
            salience = max(0.1, _float(memory.get("salience", 0.5)))
            weighted.append((_float(bias.get(style)), salience))
    if not weighted:
        return 0.0
    num = sum(value * weight for value, weight in weighted)
    den = sum(weight for _value, weight in weighted) or 1.0
    return max(-0.25, min(0.25, num / den))


def _processor_persona_bias(processor: Any, style: str) -> float:
    persona = getattr(processor, "persona", None)
    bias = getattr(persona, "doctrine_bias", {}) if persona is not None else {}
    return max(-0.25, min(0.25, _float((bias or {}).get(style))))


def _retrieval_score(record: WorkflowMemoryRecord,
                     observation: Mapping[str, Any]) -> float:
    similarity = _state_similarity(record.sim_details, observation)
    salience = _float((record.agent_memory or {}).get("salience", 0.5))
    return 0.65 * similarity + 0.35 * salience


def _strongest_opponent(opponents: Mapping[Any, Any]) -> Mapping[str, Any]:
    if not opponents:
        return {}
    return max(
        (v for v in opponents.values() if isinstance(v, Mapping)),
        key=lambda row: (_float(row.get("military", 0.0)), _float(row.get("cities", 0.0))),
        default={},
    )


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
