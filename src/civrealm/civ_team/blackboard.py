"""Shared team state. Strategist writes goals, tactical roles read them."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class GoalVector:
    expansion_weight: float = 0.25
    military_weight: float = 0.25
    tech_weight: float = 0.25
    diplomacy_weight: float = 0.25
    primary_rival_player_id: Optional[int] = None
    tech_focus: List[str] = field(default_factory=list)
    build_focus: List[str] = field(default_factory=list)
    stance: Dict[int, str] = field(default_factory=dict)
    notes: str = ""

    def normalized(self) -> "GoalVector":
        total = (self.expansion_weight + self.military_weight
                 + self.tech_weight + self.diplomacy_weight) or 1.0
        return GoalVector(
            expansion_weight=self.expansion_weight / total,
            military_weight=self.military_weight / total,
            tech_weight=self.tech_weight / total,
            diplomacy_weight=self.diplomacy_weight / total,
            primary_rival_player_id=self.primary_rival_player_id,
            tech_focus=list(self.tech_focus),
            build_focus=list(self.build_focus),
            stance=dict(self.stance),
            notes=self.notes,
        )

    def as_dict(self) -> Dict:
        return {
            "expansion": self.expansion_weight,
            "military": self.military_weight,
            "tech": self.tech_weight,
            "diplomacy": self.diplomacy_weight,
            "primary_rival": self.primary_rival_player_id,
            "tech_focus": self.tech_focus,
            "build_focus": self.build_focus,
            "stance": self.stance,
            "notes": self.notes,
        }


@dataclass
class TeamBlackboard:
    civ_id: Optional[int] = None
    turn: int = -1
    goals: GoalVector = field(default_factory=GoalVector)
    last_strategist_turn: int = -10_000
    recent_events: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    # Free-form structured channels written by minigame LLM advisors and
    # consumed by minigame tensor policy heads. Keyed by minigame id; values
    # are minigame-specific dicts (e.g. {"target_priority": [12, 7, 3]}).
    channels: Dict[str, Dict] = field(default_factory=dict)

    def log_event(self, text: str, max_items: int = 64) -> None:
        self.recent_events.append(text)
        if len(self.recent_events) > max_items:
            self.recent_events = self.recent_events[-max_items:]

    def bump(self, key: str, delta: float = 1.0) -> None:
        self.metrics[key] = self.metrics.get(key, 0.0) + delta
