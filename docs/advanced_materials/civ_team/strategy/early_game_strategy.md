# Early-Game Strategy Framework

The early game should not be a generic weighted average over expansion,
military, science, and diplomacy. It is a high-leverage phase where a few
wrong choices compound for the rest of the game. CivTeam now treats early
strategy as a small set of named openings that the LLM brain can inspect and
the tensor executors can obey through shared goals, build focus, and traces.

## Design Thesis

Use the LLM as a low-frequency political planner and the tensor agents as
high-frequency execution machinery. The LLM does not micromanage city/unit
actions. It selects or validates an opening, writes it to shared state, and
updates the `GoalVector`. Governor, Engineer, Military, and Economy then turn
that command into exact legal Freeciv actions.

This is grounded in three ideas:

- Hierarchical RL/options: an opening acts like an option, with a policy over
  tactical actions and a termination/phase condition. See Sutton, Precup, and
  Singh's options framework.
- Opening books/build orders: early game plans should be compact named scripts
  with state-dependent branching, not purely reactive one-step choices.
- Verbal/self-reflective memory: outcomes can bias future openings without
  immediate weight updates, following the spirit of Reflexion and Voyager.

## Runtime Contract

At turn `t`, the strategist sees:

```text
s_t = (obs_t, info_t, blackboard_t)
o_t = argmax_o [H(o, s_t) + UCB(o, memory)]
g'_t = blend(g_t, goal(o_t), lambda)
```

Where:

- `o_t` is one of `rapid_expansion`, `safe_expansion`, `science_economy`,
  `defensive_contact`, or `contact_diplomacy`.
- `H(o, s_t)` is the grounded heuristic score from visible Freeciv state.
- `UCB(o, memory)` is a tiny bandit bonus from prior opening outcomes.
- `g'_t` is the shared `GoalVector` consumed by tensor roles.

The selected opening is written to:

- `blackboard.opening_plan`
- `memory["early_game"]`
- `brain.opening` information-flow signals
- each env-facing trace record via `opening_plan`
- `early_game.outcomes` memory after `CivTeam.observe_reward(...)`

## Why This Helps Low-Compute LLMs

Small quantized models are weak at long-context global planning, but they can
judge a compact opening card. The `early_game_plan` swarm tool gives the
strategist a compressed, typed object:

```text
state -> selected_opening -> advisor_priority -> tensor_roles -> llm_roles
```

This lets the small model reason over a small menu rather than hallucinating a
full game plan from raw observations. The expensive part of intelligence is
therefore moved into explicit state extraction, memory, and tests.

## Research Anchors

- Options framework: hierarchical policies with temporally extended actions.
  https://www.ece.uvic.ca/~bctill/papers/learning/Sutton_etal_1999.pdf
- Population Based Training: cheap online selection/mutation of behaviors.
  https://arxiv.org/abs/1711.09846
- AlphaStar: league/self-play and population diversity for strategic games.
  https://www.nature.com/articles/s41586-019-1724-z
- ReAct: observe-think-act loops with tool-grounded reasoning.
  https://arxiv.org/abs/2210.03629
- Reflexion: memory-based verbal reinforcement without updating weights.
  https://arxiv.org/abs/2303.11366
- Voyager: iterative embodied skill improvement from feedback and memory.
  https://arxiv.org/abs/2305.16291
- SayCan: combine language intent with action affordance/safety.
  https://arxiv.org/abs/2204.01691

## Validation Standard

Passing tests is not sufficient unless the trace proves the architecture is
active. A valid early-game smoke must show:

- A named opening was selected from visible state.
- `GoalVector` weights/build focus changed because of that opening.
- Tensor-facing traces include the selected opening.
- The `brain.opening` signal is present in information flow.
- Memory can bias a later opening through `OpeningEvolutionStore`.
- A live run records reward outcomes for the selected opening, even when the
  result is only a low-information smoke reward.
