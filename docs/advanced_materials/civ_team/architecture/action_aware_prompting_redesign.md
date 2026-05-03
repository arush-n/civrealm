# Action-Aware Strategist Prompting Redesign

## Problem

The current strategist mostly emits a weight vector. That is compact and easy to validate, but it can be too indirect: the LLM may say "expand" without seeing whether the current legal surface actually offers settlers, city production, roads, or defense actions.

Action-aware prompting keeps the GoalVector contract but asks the strategist to rank concrete legal-action summaries first, then derives weights from the ranked plan.

## Proposed Contract

The strategist receives compact action affordances, not the full raw legal list:

```json
{
  "phase": "early",
  "empire": {"cities": 2, "units": 7, "max_threat": 0.2},
  "action_surface": {
    "settlement": {"count": 2, "examples": ["build city"]},
    "city_growth": {"count": 4, "examples": ["produce Settlers"]},
    "infrastructure": {"count": 8, "examples": ["build road"]},
    "defense": {"count": 3, "examples": ["fortify", "produce Warriors"]},
    "research": {"count": 5, "examples": ["research tech Pottery 63"]}
  }
}
```

It returns:

```json
{
  "ranked_priorities": [
    {"category": "settlement", "urgency": 0.9, "reason": "legal city founding exists"},
    {"category": "city_growth", "urgency": 0.8, "reason": "third city needs settler pipeline"}
  ],
  "goal": {
    "expansion": 0.55,
    "military": 0.15,
    "tech": 0.20,
    "diplomacy": 0.10,
    "build_focus": ["Settlers", "Workers"],
    "tech_focus": ["Pottery"]
  }
}
```

## Deriving The Goal Vector

The parser can back-derive weights from ranked categories when the LLM omits or misweights the goal:

| Ranked category | Weight pressure |
|---|---|
| settlement, city_growth, infrastructure | expansion |
| defense, attack, border_screen | military |
| research, economy, science_building | tech |
| diplomacy, treaty, embassy | diplomacy |

This creates a repairable path from concrete affordances to the existing GoalVector.

## Why This Is Safer Than Direct Action Selection

The strategist still does not choose unit/city actions. It ranks action categories and pressure. Tensor executors still select exact legal tuples. That preserves the "LLM as government, tensors as hands" architecture while giving the LLM more grounded context.

## Comparison To Current Design

| Aspect | Current weight-only | Action-aware |
|---|---|---|
| Context cost | Low | Medium |
| Grounding | Indirect | Explicit action-category grounding |
| Contract validation | Simple | More fields, but still Pydantic-validatable |
| Tensor handoff | GoalVector only | GoalVector plus ranked category pressure |
| Risk | Vague goals | Over-attention to immediate affordances |

## Implementation Slice

1. Add `ActionSurfaceSummary` to the environment/context payload.
2. Add optional `ranked_priorities` to strategist schema.
3. Derive missing or inconsistent GoalVector weights from ranked priorities in local repair.
4. Add a causal test: same state with settlement actions removed should reduce expansion pressure or change ranked priorities.
5. Only then expose it in live LLM runs.
