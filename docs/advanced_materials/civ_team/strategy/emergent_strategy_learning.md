# Emergent Strategy Learning

CivTeam needs LLM-side adaptation that is analogous to tensor policy learning,
but cheap enough to run with small quantized models. The implemented design is
not gradient training. It is a memory-backed policy over strategic directives:
the LLM brain receives a compact explanation, chooses or validates a directive,
and the system records outcome rewards so future directives are biased by what
worked in similar contexts.

## Components

`environment_explainer.py` answers:

```text
What is happening in the Freeciv state?
```

It compresses raw observation/info into:

- phase: founding, expansion race, crisis defense, contact management, etc.
- facts: city/unit/contact counts and threat/trust values.
- pressures: expansion, defense, science, diplomacy, development.
- affordances: whether the env currently exposes founding, production, tech,
  improvement, or diplomacy actions.
- tensor directives: compact commands for Governor, Engineer, Military, and
  Economy.

`emergent.py` answers:

```text
Given that state and past outcomes, which strategy family should govern now?
```

It chooses from named directives such as `expand_and_connect`,
`secure_borders`, `compound_science`, `diplomatic_buffer`, and
`recover_and_consolidate`.

## Learning Rule

For directive `d` in state frame `x_t`:

```text
score(d | x_t) = H(d, x_t) + UCB(d, M)
```

Where:

- `H(d, x_t)` is deterministic context fit, based on pressure/fact/affordance
  features.
- `M` is outcome memory written by `CivTeam.observe_reward(...)`.
- `UCB` gives successful under-sampled directives exploration weight.

The selected directive then modifies the strategist command:

```text
g'_t = normalize((1 - lambda) * g_t + lambda * directive_goal(d))
```

This gives the LLM stack a policy-like adaptation loop without requiring
fine-tuning or high VRAM.

## Why This Is Grounded

The design borrows from:

- Reflexion: use scalar/verbal feedback as memory for future improvement.
  https://arxiv.org/abs/2303.11366
- Voyager: embodied agents can improve over time through memory and skill
  libraries without model parameter updates.
  https://arxiv.org/abs/2305.16291
- Generative Agents: store experiences, synthesize them, and retrieve relevant
  memories during planning.
  https://arxiv.org/abs/2304.03442
- LATS: planning improves when language agents explicitly evaluate branches
  rather than only emitting one-shot actions.
  https://arxiv.org/abs/2310.04406
- Options/HRL: directives act like temporally extended strategy options over
  tactical tensor policies.
  https://www.ece.uvic.ca/~bctill/papers/learning/Sutton_etal_1999.pdf

## Practical Contract

Every meaningful strategic action trace should now prove:

- `environment_frame` exists and summarizes phase/pressure/affordances.
- `strategy_directive` exists and names a selected directive.
- `brain.directive` and `env.explanation` signals are visible in information
  flow.
- Tensor-facing trace context includes the directive and frame.
- Rewards are written to `strategy.outcomes` so future strategy selection can
  shift over time.

This creates the first version of an emergent-strategy loop: context,
directive, execution, reward, memory, and later reuse.
