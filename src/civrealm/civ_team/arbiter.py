"""Arbiter: scores proposals and picks one env-legal action per step."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.fusion import ProposalFusionScorer


@dataclass
class Proposal:
    role_name: str
    ctrl_type: str
    actor_id: int
    action_name: str
    score: float = 0.0       # role's confidence in this choice (0..1)
    urgency: float = 0.0     # situational urgency bonus
    reason: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


GOAL_BIAS: Dict[str, Dict[str, float]] = {
    "military":   {"military_weight": 1.2, "expansion_weight": 0.2},
    "engineer":   {"expansion_weight": 1.0},
    "governor":   {"expansion_weight": 0.8, "tech_weight": 0.3},
    "diplomat":   {"diplomacy_weight": 1.5},
    "science":    {"tech_weight": 1.2},
    "economy":    {"tech_weight": 0.3, "military_weight": 0.2},
    "strategist": {},
}

ROLE_BASE: Dict[str, float] = {
    "military":   1.2,
    "diplomat":   1.1,
    "governor":   1.0,
    "engineer":   0.9,
    "science":    0.8,
    "economy":    0.7,
    "strategist": 0.0,
}


class Arbiter:
    def __init__(self,
                 goal_bias: Optional[Dict] = None,
                 role_base: Optional[Dict] = None,
                 fusion_scorer: Optional[ProposalFusionScorer] = None,
                 fusion_scale: float = 0.35):
        self.goal_bias = goal_bias or GOAL_BIAS
        self.role_base = role_base or ROLE_BASE
        self.fusion_scorer = fusion_scorer or ProposalFusionScorer()
        self.fusion_scale = fusion_scale

    def priority(self, p: Proposal, bb: TeamBlackboard) -> float:
        base = self.role_base.get(p.role_name, 0.5)
        goals = bb.goals.normalized()
        bias_row = self.goal_bias.get(p.role_name, {})
        goal_term = sum(coef * getattr(goals, axis, 0.0)
                        for axis, coef in bias_row.items())
        fusion_score = 0.0
        if self.fusion_scorer is not None:
            fusion_score = self.fusion_scorer.annotate(p, bb)
        return (base + goal_term + p.urgency + 0.25 * p.score
                + self.fusion_scale * fusion_score)

    def pick(self, proposals: List[Proposal],
             bb: TeamBlackboard) -> Optional[Proposal]:
        if not proposals:
            return None
        return max(proposals, key=lambda p: self.priority(p, bb))
