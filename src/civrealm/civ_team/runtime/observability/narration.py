"""Neutral natural-language scribe for CivTeam traces and workflow reports."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional


LOADED_TERMS = {
    "bad",
    "best",
    "brilliant",
    "crushed",
    "dominated",
    "dumb",
    "failed",
    "genius",
    "good",
    "lost",
    "smart",
    "terrible",
    "won",
}


class NeutralScribe:
    """Translate structured sim details into concise, neutral language."""

    def narrate_learning_report(self,
                                report: Mapping[str, Any],
                                *,
                                max_episodes: Optional[int] = None
                                ) -> Dict[str, Any]:
        rows = list(report.get("episode_reports") or [])
        if max_episodes is not None:
            rows = rows[:max(0, int(max_episodes))]
        episode_sections = [self._learning_episode(row) for row in rows]
        overview = [
            f"Scenario {report.get('scenario_id')} ran for "
            f"{report.get('episodes')} episodes of {report.get('turns')} turns.",
            "The doctrine sequence was: "
            f"{', '.join(str(x) for x in report.get('chosen_styles', []))}.",
            "After memory updates, the selected doctrine was "
            f"{report.get('post_training_style')}.",
        ]
        text = "\n".join(overview + [
            sentence
            for section in episode_sections
            for sentence in section["sentences"]
        ])
        return {
            "kind": "civteam.neutral_scribe.v1",
            "source_kind": report.get("kind"),
            "overview": overview,
            "episodes": episode_sections,
            "bias_audit": bias_audit(text),
        }

    def narrate_workflow_report(self,
                                report: Mapping[str, Any]) -> Dict[str, Any]:
        sections = [self._workflow(row) for row in report.get("workflows", [])]
        overview = [
            f"Workflow report contains {report.get('workflow_count')} "
            "controlled scenarios.",
            f"Overall status is {bool(report.get('ok'))}.",
        ]
        text = "\n".join(overview + [
            sentence
            for section in sections
            for sentence in section["sentences"]
        ])
        return {
            "kind": "civteam.neutral_scribe.v1",
            "source_kind": report.get("kind"),
            "overview": overview,
            "workflows": sections,
            "bias_audit": bias_audit(text),
        }

    def _learning_episode(self, row: Mapping[str, Any]) -> Dict[str, Any]:
        metrics = row.get("metrics") or {}
        relations = metrics.get("relations") or {}
        final_scores = metrics.get("final_scores") or {}
        read_count = len(row.get("memory_reads") or [])
        reasoning = row.get("reasoning_summary") or {}
        sentences = [
            f"Episode {row.get('episode')}: the controlled civilization "
            f"selected the {row.get('chosen_style')} doctrine.",
            f"The decision read {read_count} prior memory "
            f"{_plural(read_count, 'record', 'records')}.",
            "The score delta relative to the comparison civilization was "
            f"{_fmt(row.get('score_delta'))}.",
            _relation_sentence(relations),
            _score_sentence(final_scores),
            (
                "The decision score ranking was: "
                f"{', '.join(str(x) for x in reasoning.get('score_ranking', []))}."
            ),
            _final_state_sentence(metrics.get("final_civs") or {}, "0"),
        ]
        return {
            "episode": row.get("episode"),
            "sentences": [s for s in sentences if s],
            "memory_read_count": read_count,
            "chosen_style": row.get("chosen_style"),
            "score_delta": row.get("score_delta"),
        }

    def _workflow(self, row: Mapping[str, Any]) -> Dict[str, Any]:
        metrics = row.get("metrics") or {}
        event_counts = metrics.get("event_counts") or {}
        sentences = [
            (
                f"Workflow {row.get('id')} used backend {row.get('backend')} "
                f"and status {bool(row.get('ok'))}."
            ),
            (
                f"The run recorded {metrics.get('turns', metrics.get('actions'))} "
                "decision steps or actions."
            ),
            _event_sentence(event_counts),
            _relation_sentence(metrics.get("relations") or {}),
            _final_state_sentence(metrics.get("final_civs") or {}, "0"),
        ]
        if "legal_rate" in metrics:
            sentences.append(
                f"The extracted action legal rate was {_fmt(metrics.get('legal_rate'))}."
            )
        return {
            "id": row.get("id"),
            "sentences": [s for s in sentences if s],
        }


def bias_audit(text: str) -> Dict[str, Any]:
    tokens = {
        token.strip(".,:;!?()[]{}\"'").lower()
        for token in str(text).split()
    }
    flagged = sorted(tokens.intersection(LOADED_TERMS))
    return {"ok": not flagged, "flagged_terms": flagged}


def _event_sentence(event_counts: Mapping[str, Any]) -> str:
    if not event_counts:
        return ""
    pieces = [
        f"{name}={count}"
        for name, count in sorted(event_counts.items())
    ]
    return "Event counts were " + ", ".join(pieces) + "."


def _relation_sentence(relations: Mapping[str, Any]) -> str:
    if not relations:
        return ""
    pieces = [
        f"{key}={_fmt(value)}"
        for key, value in sorted(relations.items())
    ]
    return "Recorded relation values were " + ", ".join(pieces) + "."


def _score_sentence(scores: Mapping[Any, Any]) -> str:
    if not scores:
        return ""
    pieces = [
        f"civ {key}: {_fmt(value)}"
        for key, value in sorted(scores.items(), key=lambda item: str(item[0]))
    ]
    return "Final scores were " + ", ".join(pieces) + "."


def _final_state_sentence(final_civs: Mapping[str, Any], civ_id: str) -> str:
    civ = final_civs.get(str(civ_id))
    if not isinstance(civ, Mapping):
        return ""
    return (
        f"Final state for civ {civ_id}: cities={civ.get('cities')}, "
        f"population={_fmt(civ.get('population'))}, "
        f"military={_fmt(civ.get('military'))}, "
        f"tech_count={civ.get('tech_count')}, "
        f"gold_bucket={civ.get('gold_bucket')}."
    )


def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def _plural(count: int, singular: str, plural: str) -> str:
    return singular if count == 1 else plural
