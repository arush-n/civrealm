"""Few-shot exemplar bank for the local strategist.

Tiny local models (qwen3.5:2b, etc.) gain far more from in-context examples
than from longer instruction prose. This bank loads `(state -> goal)` pairs
harvested from successful BC traces and injects the 1-3 most similar ones
into the strategist prompt, keyed by phase + contact bucket so a defensive
turn doesn't see expansion exemplars and vice versa.

Bank file format (JSONL, one record per line):
    {"phase": "bootstrap", "contact": false, "cities_bucket": 1,
     "goal": {"expansion": 0.6, "military": 0.1, "tech": 0.2, "diplomacy": 0.1,
              "build_focus": ["Settlers", "Granary"], "tech_focus": ["Pottery"],
              "notes": "safe early settle"},
     "outcome": "reached_3_cities_by_turn_22"}
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_BANK_PATH = Path("traces/few_shot/strategist.jsonl")


@dataclass
class FewShotExample:
    phase: str
    contact: bool
    cities_bucket: int
    goal: Dict[str, Any]
    outcome: str = ""


@dataclass
class FewShotBank:
    examples: List[FewShotExample] = field(default_factory=list)
    max_per_prompt: int = 2

    @classmethod
    def from_path(cls, path: Optional[Path] = None,
                  max_per_prompt: int = 2) -> "FewShotBank":
        target = path or DEFAULT_BANK_PATH
        examples: List[FewShotExample] = []
        if target and target.exists():
            try:
                for raw in target.read_text(encoding="utf-8").splitlines():
                    raw = raw.strip()
                    if not raw:
                        continue
                    row = json.loads(raw)
                    examples.append(
                        FewShotExample(
                            phase=str(row.get("phase", "bootstrap")),
                            contact=bool(row.get("contact", False)),
                            cities_bucket=int(row.get("cities_bucket", 1)),
                            goal=dict(row.get("goal") or {}),
                            outcome=str(row.get("outcome", "")),
                        )
                    )
            except Exception:
                examples = []
        return cls(examples=examples, max_per_prompt=max_per_prompt)

    @classmethod
    def from_env(cls) -> "FewShotBank":
        raw = os.getenv("CIVTEAM_FEW_SHOT_BANK")
        if str(raw or "").strip().lower() in {"0", "false", "off", "none", "disabled"}:
            return cls()
        path = Path(raw) if raw else None
        return cls.from_path(path)

    def exemplars_for(self, *, phase: str, contact: bool,
                      cities: int) -> List[FewShotExample]:
        if not self.examples:
            return []
        target_bucket = max(0, min(4, int(cities)))
        scored: List[tuple[int, FewShotExample]] = []
        for ex in self.examples:
            score = 0
            if ex.phase == phase:
                score += 3
            if ex.contact == bool(contact):
                score += 2
            score -= abs(ex.cities_bucket - target_bucket)
            scored.append((score, ex))
        scored.sort(key=lambda row: row[0], reverse=True)
        return [ex for score, ex in scored[: self.max_per_prompt] if score > 0]

    def render(self, examples: List[FewShotExample]) -> str:
        if not examples:
            return ""
        lines = ["Examples of good past plans (for reference, do not copy verbatim):"]
        for i, ex in enumerate(examples, start=1):
            goal_blob = json.dumps(ex.goal, sort_keys=True)
            outcome = f" -> {ex.outcome}" if ex.outcome else ""
            lines.append(
                f"[ex{i}] phase={ex.phase} contact={ex.contact} "
                f"cities~{ex.cities_bucket}{outcome}\n  goal={goal_blob}"
            )
        return "\n".join(lines)
