# CivTeam Hierarchical Interaction Framework

This document defines the practical architecture for keeping LLM agents and
tensor agents useful without letting them collide over the same game surface.

## Research Grounding

The design is a small, repo-native version of several well-tested ideas:

- [SayCan](https://say-can.github.io/) grounds language intent in action
  affordance. CivTeam mirrors this by fusing LLM/tensor/heuristic proposal
  confidence with safety, goals, and relation state before an env action can
  execute.
- [CICERO](https://www.mit.edu/~gfarina/2022/cicero/) separates language from
  strategic reasoning in a Diplomacy-like setting. CivTeam uses the same split:
  LLMs handle strategy/diplomacy semantics, while grounded policies and
  heuristics own executable Freeciv actions.
- [FeUdal Networks](https://arxiv.org/abs/1703.01161) and the
  [Options framework](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf)
  justify separate time scales: Strategist/Advisors update abstract state,
  specialists emit one-step actions.
- [MAPPO](https://arxiv.org/abs/2103.01955), [VDN](https://arxiv.org/abs/1706.05296),
  and [QMIX](https://jmlr.org/beta/papers/v21/20-081.html) motivate
  centralized information during training while preserving role-local action
  ownership during execution.
- [PSRO](https://arxiv.org/abs/2403.02227) motivates training diverse role
  policies and evaluating them as populations instead of expecting one policy
  to dominate every game phase.

## Mathematical Contract

Let:

```text
s_t = (obs_t, info_t, B_t)
B_t = blackboard_t
g_t = strategist goal vector
z_t = advisor summaries = (fronts_t, city_plans_t, strategic_flags_t)
A_t^r = legal actions owned by role r
```

Each role may only score actions in its owned action set:

```text
pi_theta^r(a | s_t, g_t, z_t), a in A_t^r
```

The LLM may only affect execution through a legal proposal or an upstream goal:

```text
q_phi^r(a | s_t, g_t, z_t) > 0 only if a in A_t^r
```

The arbiter computes:

```text
i* = argmax_i [
    base(role_i)
  + goal_bias(role_i)^T g_t
  + 0.25 score_i
  + urgency_i
  + lambda F(p_i | s_t)
]
```

where:

```text
F(p_i | s_t) =
    w_aff log(eps + affordance_i)
  + w_goal <goal_bias(role_i), g_t>
  + w_safe safety(p_i, B_t)
  + w_rel relation(p_i, B_t)
  + w_src reliability(source_i)
  + w_urg urgency_i
  - w_cost compute_cost(source_i)
```

This makes the intersection explicit: LLM/tensor/heuristic decisions only meet
inside `Proposal.extra`, `TeamBlackboard`, and the arbiter fusion score.

## Ownership Matrix

The live env action boundary stays unchanged:

```python
(ctrl_type, actor_id, action_name)
```

Role ownership:

- Strategist: writes `goals`, no env actions.
- ThreatMapAdvisor: writes `fronts`, no env actions.
- SettlementAdvisor: writes `subagent_reports["settlement_planner"]`, no env
  actions.
- DefenseAdvisor: writes `subagent_reports["defense_planner"]`, no env actions.
- ResearchAdvisor: writes `subagent_reports["research_planner"]`, no env
  actions.
- EconomyPlanningAdvisor: writes `subagent_reports["economy_planner"]`, no env
  actions.
- CityPlanAdvisor: writes `city_plans`, no env actions.
- InteractionBudgetAdvisor: writes `strategic_flags`, no env actions.
- Diplomat: owns `dipl` and meaningful `player` diplomacy.
- Military: owns combat units.
- Engineer: owns settlers/workers/explorers/infrastructure units.
- Governor: owns `city`.
- Science: owns `tech`.
- Economy: owns `gov`.
- Utility: fallback only after specialists decline.

Intersections are named state channels:

- LLM -> tensor: `goals`, `strategic_flags`.
- Tensor/heuristic -> LLM trace: `interaction_trace`, `recent_events`.
- Diplomacy/game theory -> action safety: `foreign_relations`, `fronts`.
- City planning -> city policy: `city_plans`.
- Small planners -> large LLM agents: `subagent_reports`.
- All proposal sources -> arbiter: `Proposal.extra["source"]`,
  `Proposal.extra["fusion"]`, and `Proposal.extra["ownership"]`.
- LLM swarm -> game state: read-only tools over summaries, relations, fronts,
  recent events, and memory.
- Tensor bridge -> training trace: compact records of the shared state a tensor
  policy saw before selecting from legal actions.

## Swarm And Memory Rules

The implementation borrows Swarm's useful primitives, but keeps them local and
deterministic:

- `SwarmAgentSpec`: instructions, allowed read-only tools, and allowed handoffs.
- `build_swarm_context`: executes allowed tools and records the LLM agent's
  tool context.
- `subagents`: named small planners that a larger LLM agent can call before it
  builds its prompt.
- `render_swarm_context`: adds the tool output to the LLM prompt.
- Default swarm model: `CIVTEAM_OLLAMA_SWARM_MODEL`, falling back to
  `qwen3.5:0.8b`.

LLM agents do not directly mutate the env. They may only:

- Write a `GoalVector` if they are the Strategist.
- Return an exact legal action through a role adapter.
- Read state through their allowed tools.
- Record diagnostics in namespaced memory.

Memory rules:

- Every memory entry has `(namespace, key, writer, turn, confidence, tags)`.
- A namespace is owned by its first writer.
- Cross-writer overwrites are rejected unless the namespace is explicitly
  shared.
- Shared blackboard fields have single owners:
  `goals=strategist`, `foreign_relations=env`, `fronts=threat_map`,
  `city_plans=city_plan`, `strategic_flags=interaction_budget`.

This prevents sub-agents from overwriting each other while still allowing
information to move upward into the arbiter, LLM prompts, tensor policies, and
training traces.

Current larger-agent calls:

- Strategist calls `settlement_planner`, `defense_planner`,
  `research_planner`, and `economy_planner`.
- Diplomat calls `defense_planner`.
- Science calls `research_planner` and `economy_planner`.

Current small-agent purposes:

- `settlement_planner`: whether to settle, produce settlers/workers, or
  consolidate.
- `defense_planner`: whether to survive, deter, or patrol; which defensive
  production and unit-order keywords matter.
- `research_planner`: tech queue and rationale under current goals/threats.
- `economy_planner`: tax/science/government posture.

The heavier `CIVTEAM_OLLAMA_MODEL` can still be used for non-swarm experiments,
but the live swarm path intentionally defaults to a smaller faster model so
grounded tool context, memory, and legality checks provide most of the
reliability while the model supplies compact semantic judgment.

## Training Architecture

Fast path before more Freeciv compute:

1. Run smoke traces with `--trace-out`.
2. Load traces through `TracePolicyDataset`.
3. Train `offline_distill.SourceRolePriorNet` to predict role/source priors
   from compact state features.
4. Use the prior to initialize or sanity-check a learned arbiter.
5. Only then run PPO/MAPPO-style role training.

JAX scope:

- Do not port the live Freeciv client/server env unless we replace the backend.
- Use `train/jax_replay.py` for trace replay and GAE arrays when JAX is
  installed.
- Fall back to NumPy when JAX is unavailable.

This gives us a quick training loop without pretending the Docker/WebSocket
Freeciv simulator is a pure JAX environment.
