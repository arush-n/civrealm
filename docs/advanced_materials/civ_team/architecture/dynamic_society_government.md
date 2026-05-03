# Dynamic Society Government Layer

This layer models the civilization as an institution with office holders rather
than a single prompt persona. It is intentionally bounded: personalities,
factions, ambition, and succession may change advisor reports, council scores,
and parent routing pressure, but they may not bypass Freeciv legality,
ownership, source governance, or tensor executor contracts.

## Design Thesis

The LLM side should behave like a government and the tensor side should behave
like civil service and military execution. The manager/worker split follows
hierarchical RL: high-level agents communicate goals at a slower time scale
while lower-level workers produce primitive actions. CivTeam implements this as:

```text
environment state -> government leader -> departments -> advisors
                 -> LLM goals/directives -> tensor executors -> env tuple
```

The society layer adds heterogeneity inside the government:

```text
office holder h_i = (office, age, tenure, legitimacy, loyalty,
                     risk_tolerance, personality, faction, ambition)

personality = {openness, discipline, coalition, honor, power_drive}
```

Council scoring is still bounded by identity and game pressure:

```text
score_i(p) =
  domain_fit_i(p)
  + doctrine_bias_i(p)
  + identity_alignment(p)
  - risk(p) * (1 - risk_tolerance_i)
  + bounded_ambition_bonus_i(p)
  + bounded_coalition_bonus_i
```

This means a restless war minister can argue harder for deterrence, but cannot
directly move a unit or override the arbiter.

## New Advisor Purposes

- `public_mood`: estimates domestic consent from city growth and threat pressure, then escalates legitimacy risk upward.
- `ambition_broker`: reports high ambition, low loyalty, and faction pressure so divergence is visible and bounded.
- `succession_council`: watches old or unstable office holders and records continuity risk.
- `strategy_tutor`: raises long-horizon Freeciv doctrine questions, especially early growth, defense timing, and research bottlenecks.
- `mechanics_tutor`: remains the concrete Freeciv mechanics hint agent.
- `diplomacy_review`: remains the treaty risk reviewer; it can warn or veto through authority policy, not by directly mutating actions.

## Why This Is Not Hardcoded Gameplay

The new advisors do not choose action strings. They publish reports and latent
requests. Parent agents may call them, ignore them, or use their context in LLM
prompts. Tensor policies still receive goals, legal action surfaces, city/front
plans, and scoped context; the training path should learn which low-level action
best satisfies those commands.

## Succession And Regime Change

`TeamBlackboard.begin_turn()` advances society time every configured block of
Freeciv turns. Holders age, gain tenure, and can be replaced when age or
instability crosses the succession threshold. The replacement preserves:

- the office and jurisdiction,
- the shared civilization identity,
- predecessor provenance,
- bounded random personality and faction traits.

This produces changing political texture without changing the external action
contract:

```text
env action = (ctrl_type, actor_id, action_name)
```

## Research Grounding

- Generative Agents supports natural-language memory, reflection, and planning as mechanisms for believable multiagent social behavior. The CivTeam society layer copies the bounded version of that idea: office holders accumulate reports and succession history, while memories stay scoped and traceable.
- FeUdal Networks and Feudal Multi-Agent Hierarchies support the manager/worker separation: high-level managers set abstract goals while workers act at the primitive environment tick.
- Cicero supports the separation of strategic reasoning from language/action generation in mixed cooperative/competitive strategy games. CivTeam follows that pattern by keeping diplomacy review, threat analysis, and tactical execution distinct.
- Computational social choice and weighted voting games support explicit vote weights, coalitions, and institutional decision rules. CivTeam uses this as a traceable council model rather than a hidden prompt preference.
- Diplomacy negotiation research shows that commitments, broken agreements, and sanctioning matter in multiagent games. CivTeam uses diplomacy review and public/authority pressure as bounded mechanisms for this instead of allowing unreviewed concessions.

Canonical sources:

- Generative Agents: https://research.google/pubs/generative-agents-interactive-simulacra-of-human-behavior/
- FeUdal Networks: https://proceedings.mlr.press/v70/vezhnevets17a.html
- Feudal Multi-Agent Hierarchies: https://arxiv.org/abs/1901.08492
- CICERO/Diplomacy strategic reasoning: https://www.mit.edu/~gfarina/2022/cicero/
- Computational Social Choice handbook: https://cs.duke.edu/books/handbook-computational-social-choice
- Weighted Voting Games: https://www.cambridge.org/core/books/abs/handbook-of-computational-social-choice/weighted-voting-games/E4F0F2747B7A7DAB0931D790F63CBD58
- Negotiation and honesty in Diplomacy: https://www.nature.com/articles/s41467-022-34473-5

## Validation Requirements

- `validate_ecosystem()` must pass and every office holder must have bounded personality.
- Advisor tests must prove the new advisors publish reports and upward requests without env actions.
- Trace validation must show the parent government receives `latent_request` records and can route departments from them.
- Long-run tests must compare source distribution and growth outcomes, not just legality.
