"""Pydantic schemas for local LLM JSON contracts."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from civrealm.civ_team.blackboard import GoalVector


class _CivTeamJSON(BaseModel):
    model_config = ConfigDict(extra="ignore")


class GoalVectorResponse(_CivTeamJSON):
    expansion: float = Field(0.25, ge=0.0, le=1.0)
    military: float = Field(0.25, ge=0.0, le=1.0)
    tech: float = Field(0.25, ge=0.0, le=1.0)
    diplomacy: float = Field(0.25, ge=0.0, le=1.0)
    primary_rival: Optional[int] = None
    stance: Dict[int, str] = Field(default_factory=dict)
    tech_focus: List[str] = Field(default_factory=list)
    build_focus: List[str] = Field(default_factory=list)
    notes: str = Field("", max_length=240)

    @field_validator("expansion", "military", "tech", "diplomacy", mode="before")
    @classmethod
    def _coerce_weight(cls, value: Any) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return 0.25
        return max(0.0, min(1.0, parsed))

    @field_validator("primary_rival", mode="before")
    @classmethod
    def _coerce_primary_rival(cls, value: Any) -> Optional[int]:
        if value is None:
            return None
        text = str(value).strip().lower()
        if text in {"", "none", "null", "unknown", "-1"}:
            return None
        try:
            return int(float(text))
        except (TypeError, ValueError):
            return None

    @field_validator("tech_focus", "build_focus", mode="before")
    @classmethod
    def _coerce_string_list(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            return [str(value)]
        return [str(item) for item in value if item]

    @field_validator("stance", mode="before")
    @classmethod
    def _coerce_stance_keys(cls, value: Any) -> Dict[int, str]:
        if not isinstance(value, dict):
            return {}
        allowed = {"cooperative", "neutral", "wary", "hostile"}
        out: Dict[int, str] = {}
        for key, stance in value.items():
            try:
                player_id = int(key)
            except (TypeError, ValueError):
                continue
            normalized = str(stance).lower().strip()
            out[player_id] = normalized if normalized in allowed else "neutral"
        return out

    @field_validator("notes", mode="before")
    @classmethod
    def _coerce_notes(cls, value: Any) -> str:
        return str(value or "")[:240]

    @model_validator(mode="after")
    def _nonzero_weights(self) -> "GoalVectorResponse":
        total = self.expansion + self.military + self.tech + self.diplomacy
        if total <= 1e-9:
            self.expansion = self.military = self.tech = self.diplomacy = 0.25
        return self

    def to_goal_vector(self) -> GoalVector:
        return GoalVector(
            expansion_weight=self.expansion,
            military_weight=self.military,
            tech_weight=self.tech,
            diplomacy_weight=self.diplomacy,
            primary_rival_player_id=self.primary_rival,
            tech_focus=list(self.tech_focus),
            build_focus=list(self.build_focus),
            stance=dict(self.stance),
            notes=self.notes,
        )


class LegalActionChoiceResponse(_CivTeamJSON):
    action: str = Field(..., min_length=1)
    reason: str = Field("", max_length=240)


class TechChoiceResponse(_CivTeamJSON):
    tech: str = Field(..., min_length=1)
    reason: str = Field("", max_length=240)


def goal_vector_format_schema() -> Dict[str, Any]:
    """Compact JSON schema for Ollama structured-output mode.

    Recent Ollama versions accept a JSON schema object as `format` and will
    constrain decoding so the model literally cannot emit invalid keys or
    wrong-typed values. This eliminates the contract-repair retry round-trip
    on small models that otherwise hallucinate fields like {"strategy": ...}.
    """
    weight = {"type": "number", "minimum": 0.0, "maximum": 1.0}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["expansion", "military", "tech", "diplomacy"],
        "properties": {
            "expansion": weight,
            "military": weight,
            "tech": weight,
            "diplomacy": weight,
            "primary_rival": {"type": ["integer", "null"]},
            "stance": {
                "type": "object",
                "additionalProperties": {
                    "type": "string",
                    "enum": ["cooperative", "neutral", "wary", "hostile"],
                },
            },
            "tech_focus": {"type": "array", "items": {"type": "string"}},
            "build_focus": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "string", "maxLength": 240},
        },
    }


def schema_text(model: type[BaseModel]) -> str:
    """Compact JSON schema text for prompts."""
    return json.dumps(
        {
            "properties": {
                name: _field_hint(name)
                for name in model.model_fields
            },
            "additionalProperties": False,
        },
        sort_keys=True,
    )


def _field_hint(name: str) -> str:
    hints = {
        "expansion": "number 0..1",
        "military": "number 0..1",
        "tech": "number 0..1",
        "diplomacy": "number 0..1",
        "primary_rival": "integer or null",
        "stance": "object mapping player_id to cooperative|neutral|wary|hostile",
        "tech_focus": "array of strings",
        "build_focus": "array of strings",
        "notes": "short string",
        "action": "exact legal action string",
        "reason": "short string",
    }
    return hints.get(name, "JSON value")
