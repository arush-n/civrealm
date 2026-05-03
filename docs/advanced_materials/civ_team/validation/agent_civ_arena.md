# Agent-Civ Arena Framework

## Purpose

The live Freeciv server is the final judge, but it is too expensive for every
agent-interaction experiment. The agent-civ arena is a small deterministic
Markov-game testbed for checking whether whole civilizations interact coherently
before we move back to Docker.

It is not a replacement for Freeciv physics. It is a pressure chamber for the
architecture:

```text
LLM brain roles:
  strategist, diplomat, science

Tensor executor roles:
  military, engineer, governor, economy

Every arena turn:
  each civ emits one action per role
  env resolves diplomacy, combat, expansion, production, science, economy
  rewards are score deltas from city/pop/military/tech/gold/relation state
```

## Mathematical Shape

The arena is a simultaneous stochastic game:

```text
G = (N, S, {A_i}, P, {R_i}, O, gamma)
```

where each civilization `i` has a role-factored action:

```text
a_i = (
  a_i^strategist,
  a_i^diplomat,
  a_i^military,
  a_i^engineer,
  a_i^governor,
  a_i^science,
  a_i^economy
)
```

The state is intentionally compact:

```text
s_i = [cities, population, settlers, workers, military, science, gold, techs, relations]
```

The high-level brain chooses a goal vector:

```text
g_i in Delta^4 = [expansion, military, tech, diplomacy]
```

The executor roles then choose concrete arena actions:

```text
pi_executor^r(a | s_i, g_i, public_opponents)
```

This mirrors our Freeciv design: LLMs act as slower-time-scale command and
rationale producers, while tensor policies act as faster-time-scale embodied
controllers.

## Research Grounding

This split is grounded in hierarchical RL and multi-agent control:

- Sutton, Precup, and Singh's options framework
  (https://www.ece.uvic.ca/~bctill/papers/learning/Sutton_etal_1999.pdf)
  treats high-level decisions as temporally extended actions rather than
  primitive moves.
- FeUdal Networks
  (https://proceedings.mlr.press/v70/vezhnevets17a.html) decouple a slower
  manager from faster workers, matching our "politicians/upper class" and
  "hands/wheels" split.
- The common-information approach
  (https://arxiv.org/abs/1209.1695) says decentralized controllers need shared
  information state; our arena observations explicitly expose common public
  opponent summaries and relation state.
- COMA-style multi-agent learning
  (https://arxiv.org/abs/1705.08926) motivates keeping role-factored traces so
  we can later add counterfactual credit assignment: "what if only engineer
  changed while the rest of the civ held fixed?"

## New Environments

`MultiCivArenaEnv`

Runs simultaneous civ-vs-civ turns. It accepts a mapping:

```python
{
    0: [ArenaAction(...), ...],
    1: [ArenaAction(...), ...],
}
```

and returns per-civ observations, rewards, termination flags, and an event
ledger.

`ArenaRoleTrainingEnv`

Trains one executor role at a time. The learner chooses only, for example,
`engineer`, while scripted teammates fill strategist/diplomat/military/etc. and
the opponent plays a complete scripted civilization.

`ArenaCivTrainingEnv`

Trains the brain layer. The learner chooses a strategic style, then the arena
converts that style into all role actions for one civ against a scripted
opponent.

## Why This Helps

The arena gives us falsifiable checks that unit tests alone cannot:

- Do all roles fire in the same turn without overwriting each other?
- Does diplomacy change later combat incentives?
- Does a military brain actually cause military/economy/governor behavior to
  move together?
- Can a role policy improve a civ-level reward while the rest of the civ still
  acts?
- Can we generate cheap traces for counterfactual role ablations?

Acceptance is not "it passes pytest." Acceptance is a trace where the civ has a
coherent multi-turn posture: expansion creates cities, diplomacy changes
relations, military reacts to relations, science unlocks tech, and rewards move
with the resulting civilization state.
