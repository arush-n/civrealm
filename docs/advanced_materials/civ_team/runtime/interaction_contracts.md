# CivTeam Interaction Contracts

This note defines the architectural contracts between CivTeam agents. It is
about system semantics: who is allowed to decide what, what crosses each
boundary, and how tool-like calls are represented.

## Core Boundary

CivRealm accepts exactly one env action per step:

```python
(ctrl_type, actor_id, action_name)
```

CivTeam treats that tuple as the final tool call. Every role may propose, but
only the arbiter is allowed to emit the final action. A `None` action means
"no useful proposal remains; let the env advance/end the turn if appropriate."

## Research Frame

The v1 interaction contract follows five embodied-agent patterns:

- [SayCan](https://arxiv.org/abs/2204.01691): combine language intent with
  grounded policy affordance.
- [ReAct](https://arxiv.org/abs/2210.03629): treat env actions as tool calls in
  an observe/decide/act loop.
- [Reflexion](https://arxiv.org/abs/2303.11366): keep feedback as memory before
  doing weight updates.
- [Voyager](https://arxiv.org/abs/2305.16291): use environment feedback and
  self-verification to grow reliable behavior.
- [LLaRP](https://arxiv.org/abs/2310.17722): validate language-conditioned
  policies through embodied interaction.

Framework decision:

- Keep the per-step game controller framework-free.
- Use `RoleContext -> ActionDecision -> Proposal -> Arbiter -> env tuple`
  instead of a chat/conversation framework inside the game loop.
- Agentic frameworks may still be useful outside the loop for benchmark
  orchestration, trace analysis, and human-in-the-loop reports.
- See `docs/advanced_materials/civ_team/runtime/agentic_framework_review.md`.
- See `docs/advanced_materials/civ_team/architecture/game_theory_configuration.md` for the
  game-theoretic training, memory, arbitration, and LLM/tensor configuration.
- See `docs/advanced_materials/civ_team/strategy/low_compute_llm_strategy.md` for the
  lower-powered LLM budget, routing, caching, and distillation rules.
- See `docs/advanced_materials/civ_team/architecture/design_theory_and_proofs.md` for proof
  sketches behind ownership, memory, swarm tools, tensor bridges, and fusion.
- The ownership/intersection layer also follows:
  [CICERO](https://www.mit.edu/~gfarina/2022/cicero/) for separating dialogue
  and strategic reasoning in Diplomacy-like games,
  [FeUdal Networks](https://arxiv.org/abs/1703.01161) and
  [Options](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf)
  for manager/worker temporal abstraction,
  [MAPPO](https://arxiv.org/abs/2103.01955) for centralized-training /
  decentralized-role execution,
  [QMIX](https://jmlr.org/beta/papers/v21/20-081.html) and
  [VDN](https://arxiv.org/abs/1706.05296) for value decomposition and role
  information channels,
  and [PSRO](https://arxiv.org/abs/2403.02227) for scalable game-theoretic
  policy populations.

Formal state and action boundary:

```text
s_t = (obs_t, info_t, blackboard_t)
A_t = legal env actions = {(ctrl_type, actor_id, action_name)}
g_t = LLMStrategist(s_t) in Delta^4
B_t = foreign_relations_t = compact opponent / ally belief state
```

Tensor role policy:

```text
pi_theta^r(a | s_t, g_t, A_t^r)
  = softmax(f_theta^r(E_state(s_t), E_goal(g_t), E_action(a)))
```

LLM role choice:

```text
q_phi^r(a | s_t, g_t, A_t^r)
  = 1 if LLM returns exact legal action a, else 0
```

Arbiter choice:

```text
i* = argmax_i [
  base(role_i)
  + goal_bias(role_i)^T g_t
  + 0.25 * score_i
  + urgency_i
  + critic_delta_i
]
```

Future SayCan-style fusion, after trace validation:

```text
a* = argmax_{a in A_t^r} [
  alpha * log q_phi^r(a | s_t, g_t)
  + beta * log pi_theta^r(a | s_t, g_t)
  + gamma * safety(a)
]
```

Implemented v1 fusion score:

```text
F(p_i | s_t) =
    w_aff * log(eps + affordance_i)
  + w_goal * <goal_bias(role_i), g_t>
  + w_safe * safety(p_i, B_t)
  + w_rel * relation(p_i, B_t)
  + w_src * reliability(source_i)
  + w_urg * urgency_i
  - w_cost * compute_cost(source_i)
```

The arbiter still keeps the original priority formula, but now adds a small
scaled `F(p_i | s_t)` term and records the breakdown in `Proposal.extra`.
This is the concrete intersection between LLM intent, tensor-policy affordance,
game-theoretic opponent state, and low-compute routing.

## Ownership And Intersection Contract

The core rule is: unique game domains stay owned by one role, and roles only
intersect through named blackboard fields.

Ownership:

- Strategist writes `GoalVector`; it never emits env actions.
- ThreatMapAdvisor writes `fronts`; it never emits env actions.
- SettlementAdvisor writes `subagent_reports["settlement_planner"]`; it never
  emits env actions.
- DefenseAdvisor writes `subagent_reports["defense_planner"]`; it never emits
  env actions.
- ResearchAdvisor writes `subagent_reports["research_planner"]`; it never
  emits env actions.
- EconomyPlanningAdvisor writes `subagent_reports["economy_planner"]`; it never
  emits env actions.
- CityPlanAdvisor writes `city_plans`; it never emits env actions.
- InteractionBudgetAdvisor writes `strategic_flags`; it never emits env actions.
- Diplomat owns `dipl` and meaningful `player` diplomacy.
- Military owns combat-capable `unit` actions.
- Engineer owns civilian `unit` actions such as settlers, workers, explorers,
  caravans, and infrastructure.
- Governor owns `city`.
- Science owns `tech`.
- Economy owns `gov`.
- Utility is last-resort fallback only.

Permitted intersections:

- `goals`: Strategist -> all specialist roles and tensor policies.
- `fronts`: ThreatMapAdvisor -> Military, Governor, Economy, Arbiter fusion.
- `city_plans`: CityPlanAdvisor -> Governor, Engineer, tensor city policies.
- `subagent_reports`: narrow planner reports -> Strategist, Diplomat, Science,
  Governor, Engineer, tensor bridge, and trace tooling.
- `foreign_relations`: env facts -> Strategist, Diplomat, Military, Arbiter.
- `strategic_flags`: InteractionBudgetAdvisor -> LLM/tensor routing decisions.
- `Proposal.extra`: local action evidence -> Arbiter/fusion/trace.
- `agent memory`: namespaced, writer-owned facts used for continuity across
  turns.
- `swarm tools`: read-only LLM tool calls that gather exactly the state an LLM
  role is allowed to inspect.

Forbidden intersections:

- A role should not emit an action for another role's controller namespace.
- Advisors should never emit env actions.
- Roles should not directly call each other.
- LLM agents should not bypass legality checks or game-theory grounding.
- Tensor policies should not receive unbounded raw LLM text in the env loop.

Code locations:

- `src/civrealm/civ_team/architecture/ownership.py`: role contracts and proposal ownership
  checks.
- `src/civrealm/civ_team/coordinator.py`: annotates proposals and rejects
  cross-domain proposals before arbitration.
- `src/civrealm/civ_team/fusion.py`: computes the shared proposal score.
- `src/civrealm/civ_team/roles/advisors.py`: upward-only sub-agents.
- `src/civrealm/civ_team/memory.py`: namespaced stateful agent memory with
  overwrite guards.
- `src/civrealm/civ_team/llm/swarm_runtime.py`: repo-native Swarm-style
  routines, tools, and handoff metadata for LLM roles.
- `src/civrealm/civ_team/llm/tools.py`: read-only tools over game state,
  advisor state, relation state, recent events, and memory.
- `src/civrealm/civ_team/agent_bridge.py`: records the shared context seen by
  tensor-policy calls.

## Shared Data Contracts

`RoleContext`

- `observation`: raw env observation for state lookup.
- `info`: env metadata, including `available_actions` and optional `llm_info`.
- `blackboard`: shared team memory and strategic state.
- `already_planned_actors`: turn-local actor suppression set.
- `legal_cache`: per-context cache of readable legal actions.

Observation dialects:

- `LLMWrapper` preserves raw Freeciv observation keys such as `player`, `unit`,
  `city`, and `dipl`, and enriches `info` with `llm_info`.
- Tensor wrappers may expose split keys such as `others_player`,
  `others_unit`, and `others_city`.
- CivTeam helpers must accept both dialects; final actions still remain the
  same `(ctrl_type, actor_id, action_name)` tuple.

`Proposal`

- `role_name`: owner of the recommendation.
- `ctrl_type`: env controller namespace, such as `unit`, `city`, `tech`, `gov`,
  `dipl`, or `player`.
- `actor_id`: env actor identifier inside the controller namespace.
- `action_name`: readable or raw action string accepted by the active wrapper.
- `score`: role confidence, normalized loosely to `0..1`.
- `urgency`: local priority bonus for immediate tactical pressure.
- `reason`: human-readable diagnostic text.
- `extra`: optional structured metadata for future learned arbiters.

`ActionDecision`

- Code location: `src/civrealm/civ_team/interaction.py`.
- Normalizes role-local outputs before proposal creation.
- Accepts the current tensor-policy shape: `(action_name, score)`.
- Accepts the current LLM adapter shape: `action_name`.
- Rejects invalid actions by setting `action_name=None`, allowing the role to
  fall back without throwing.
- Carries `source`, such as `llm`, `tensor_policy`, `heuristic`, or `utility`.

`Proposal.extra["source"]`

- Records where the final proposal came from.
- Lets blackboard/debug tooling distinguish LLM decisions from tensor-policy
  decisions and heuristic fallbacks.
- Preserves the env-facing tuple shape, so `env.step` still receives only
  `(ctrl_type, actor_id, action_name)`.

`interaction_trace`

- Stored on `TeamBlackboard`.
- Contains one JSON-serializable record for each selected env action.
- Records `role`, `source`, `score`, `urgency`, `proposal_count`, current
  `goal`, `foreign_relations`, `fronts`, `city_plans`, `strategic_flags`,
  ownership proof, fusion breakdown, final action object, final `action_tuple`,
  and `legal_actions`.
- Written by `run_team --trace-out traces/runs/name.jsonl`.
- Validated by `python -m civrealm.civ_team.runtime.observability.smoke_validator`.

`foreign_relations`

- Stored on `TeamBlackboard`.
- Refreshed from visible `others_player`, `others_unit`, and `others_city`
  before roles propose actions when tensor-style observations are present.
- Also derives the same facts from raw Freeciv `player`, `unit`, `city`, and
  `dipl` observations when running under `LLMWrapper`.
- Contains one compact record per visible civilization: player id, diplomatic
  state, score, love, visible units/cities, threat, trust, stance, strategy,
  and evidence.
- Updates `GoalVector.stance` and `GoalVector.primary_rival_player_id` so
  Strategist, Diplomat, Arbiter traces, and later tensor policies see the same
  grounded game facts.

`fronts`

- Written by ThreatMapAdvisor from `foreign_relations`.
- Contains `max_threat`, `mean_trust`, `primary_rival`, `hostile_players`, and
  `defense_posture`.
- Lets Military/Governor/Economy react to war pressure without each role
  reinterpreting opponent state separately.

`city_plans`

- Written by CityPlanAdvisor from goals, city observations, and fronts.
- Contains per-city focus, keywords, threat, size, and reason.
- Lets Governor and tensor city policies share one city specialization signal.

`strategic_flags`

- Written by InteractionBudgetAdvisor.
- Contains cheap routing flags such as `llm_budget_mode`, `need_defense`, and
  `need_diplomacy`.
- Keeps small LLMs on strategic or diplomatic intersections instead of using
  them for every unit/city action.

`agent memory`

- Stored on `TeamBlackboard.memory`.
- Namespaces are owned by their first writer by default.
- Cross-writer overwrites are rejected unless the call explicitly opts into a
  shared namespace.
- Used for strategist goals, advisor summaries, swarm tool traces, and tensor
  bridge context.
- Exposed in `snapshot()["memory"]` and selected trace records.

`swarm runtime`

- The live game loop does not import a heavyweight agent framework.
- CivTeam implements the useful Swarm primitives locally: agent instructions,
  read-only tools, and handoff metadata.
- LLM agents receive a rendered swarm context in their prompt.
- Larger LLM agents may call named small planner agents before prompting:
  Strategist calls settlement, defense, research, and economy planners; Science
  calls research and economy planners; Diplomat calls defense planner.
- Tool calls are side-effect limited: they read game/advisor/memory state and
  write only diagnostic memory/metrics, never env actions.
- Current LLM swarm agents: `strategist`, `diplomat`, and `science`.

`small planner agents`

- `settlement_planner`: reports expansion posture, target city count, settler
  action count, worker action count, and city build keywords.
- `defense_planner`: reports survive/deter/patrol priority, primary rival,
  defensive city keywords, and unit-order intent.
- `research_planner`: reports tech queue, legal tech sample, legal count, and
  rationale.
- `economy_planner`: reports government/rate posture and target tax/science
  rates.
- These reports are called by larger agents and passed through
  `subagent_reports`; they do not overwrite `goals`, `fronts`, `city_plans`, or
  env actions.

`tensor bridge`

- Before a tensor policy is called, CivTeam records a compact digest of the
  visible shared state: goals, fronts, city plan, strategic flags, legal-action
  count, and memory namespaces.
- The tensor policy API stays unchanged: `act_unit(ctx, actor_id, legal)` or
  `act_city(ctx, actor_id, legal)`.
- This proves the tensor agent can read LLM/advisor state without the LLM
  directly controlling tensor logits.

`GoalVector`

- Written by the Strategist.
- Read by tactical roles, neural policies, and the arbiter.
- Represents strategic pressure, not a direct command.

## Control Semantics

The per-step loop is:

```text
obs/info
  -> Strategist may update GoalVector
  -> Larger LLM agents may call small planner agents for reports
  -> Advisors write upward summaries: fronts, city_plans, strategic_flags
  -> LLM roles gather state through read-only swarm tools
  -> Tensor roles receive RoleContext plus tensor bridge memory
  -> Coordinator asks each role for proposals
  -> Coordinator enforces ownership and annotates intersections
  -> Coordinator suppresses already-planned actors
  -> optional Critic adjusts close calls
  -> Arbiter applies fusion score and picks one Proposal
  -> CivTeam records sticky actor/action memory
  -> env.step((ctrl_type, actor_id, action_name))
```

Roles do not call the environment. Roles are planners, not executors.

The arbiter is the only component that resolves conflicts between roles. This
keeps the single-action env contract explicit and makes it possible to replace
the heuristic arbiter with a learned one later.

## Tool-Like Calls

CivTeam has three distinct tool-call surfaces:

1. Env action call
   The final `(ctrl_type, actor_id, action_name)` sent to `env.step`.

2. LLM JSON call
   Ollama adapters call `/api/chat` and expect JSON that maps into a structured
   local object, such as `GoalVector` or a legal action choice.

3. Neural policy action scoring
   `GoalConditionedPolicy` scores a list of legal action strings and returns one
   legal string plus a confidence-like score.

LLM and neural calls are normalized into `ActionDecision` before they can become
`Proposal` objects. Only the env action call changes game state.

## Role Ownership

Strategist

- Owns long-horizon priorities.
- Writes `GoalVector`.
- Does not emit env actions.

Diplomat

- Owns diplomacy controller actions.
- Skips chat and unsafe treaty churn in heuristic mode.
- LLM mode may choose from legal actions but must still return a legal string.
- Reads `foreign_relations` and rejects legal-but-ungrounded LLM diplomacy
  choices, such as unilateral concessions to hostile high-threat rivals.

Military

- Owns combat-capable units.
- May use a policy for action scoring.
- Should not own settlers/workers/scouts unless the unit type is explicitly
  military.

Engineer

- Owns settlers, workers, engineers, explorers, scouts, and caravans.
- Persistent orders like `build road`, `irrigation`, and `mine` are sticky for
  the rest of the turn.

Governor

- Owns city production and city-level choices.
- City actions are sticky for the rest of the turn to avoid production flip
  loops.

Science

- Owns research decisions.
- Follows strategist `tech_focus` when no LLM is present.

Economy

- Owns government and tax decisions.
- Should only propose changes that differ from current observed state.

Utility

- Last-resort fallback for unclaimed useful actions.
- Skips noisy global controllers: `player`, `gov`, and `dipl`.

## Sticky Action Semantics

Some actions are semantically "one decision per turn" even if the env continues
to list them as available. CivTeam records these in
`TeamBlackboard.completed_actors_this_turn`.

Always sticky by controller:

- `city`
- `gov`
- `tech`
- `player`
- `dipl`

Sticky unit actions include persistent orders:

- `build road`
- `build railroad`
- `irrigation`
- `mine`
- `transform`
- `cultivate`
- `plant`
- `fortify`
- `sentry`
- `auto explore`
- `explore`
- `pillage`
- `fortress`
- `airbase`
- `pollution`

Movement remains non-sticky so a unit can spend multiple movement points in one
turn.

## Failure And Fallback Semantics

LLM failure:

- The role logs an event on the blackboard.
- The role falls back to heuristic behavior.
- The failure does not stop the game loop.

Policy failure:

- The role logs an event on the blackboard.
- The role falls back to heuristic behavior.

No proposals:

- `CivTeam.act` returns `None`.
- The env receives no-op/end-turn semantics.

Invalid or noisy legal actions:

- Roles are expected to filter them before proposal.
- Utility should not revive skipped global/noisy controller actions.

## Observability

`TeamBlackboard.recent_events` is the primary trace of inter-agent decisions.
Each chosen action should leave a compact event:

```text
T12 engineer[tensor_policy] -> unit:108:build road
```

`TeamBlackboard.metrics` tracks role action shares:

```python
role_action.engineer
role_action.governor
role_action.science
source_action.llm
source_action.tensor_policy
source_action.heuristic
source_action.utility
fallback.invalid_llm
fallback.invalid_tensor
fallback.ungrounded_llm_diplomacy
goal_source.llm
goal_source.heuristic
ownership.rejected
ownership.intersection.<domain>
advisor.threat_map
advisor.city_plan
advisor.interaction_budget
subagent.call.<caller>.<subagent>
subagent.report.<subagent>
swarm.agent.<role>
swarm.tool.<tool_name>
bridge.tensor_context.<role>
memory.write.<namespace>
memory.write.rejected
state_write.rejected
llm.call.<role>
llm.cache_hit.<role>
llm.skipped.<role>.<reason>
```

These are architecture-level diagnostics, not training metrics.

Intentional LLM budget skips should not increment `fallback.invalid_llm`.
Instead, they should log a readable event and increment `llm.skipped.*`
metrics, then continue through the role's heuristic fallback path.

Legal but game-theoretically ungrounded LLM diplomacy choices should increment
`fallback.ungrounded_llm_diplomacy`, log the reason, and fall back to a
relation-aware heuristic action.

## Open Design Decisions

Arbiter contract

- Today: heuristic priority formula.
- Next: learned arbiter can consume `Proposal.extra`, role scores, blackboard
  goals, and short-term outcome labels.

LLM scope

- Today: one Ollama model can back Strategist, Diplomat, and Science.
- Later: role-specific adapters or different model sizes can be benchmarked.

Action semantics

- Today: roles reason over env action strings.
- Later: action strings should be normalized into typed intents before scoring,
  while preserving the env tuple as the final executable call.

Memory scope

- Today: blackboard stores turn-local sticky actors, recent events, compact
  foreign-relation beliefs, fronts, city plans, strategic flags, and
  coordination trace records.
- Later: add longer-lived commitments such as reserved settlers, treaty
  commitments, timed invasion plans, and learned option state.

## Non-Compute Regression Checks

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_team_control_flow.py tests\civ_team\test_interaction_contracts.py
```

This validates the interaction contracts without launching Freeciv, Docker,
Ollama, or training.

## Smoke Trace Commands

Heuristic full-team smoke:

```powershell
.\.venv\Scripts\python.exe -m civrealm.civ_team.run_team --mode heuristic --max-turns 50 --trace-out traces/runs/heuristic.jsonl --fail-on-silent-fallback
```

Ollama strategist smoke:

```powershell
curl http://localhost:11434/api/tags
.\.venv\Scripts\python.exe -m civrealm.civ_team.run_team --mode ollama_strategist --max-turns 20 --trace-out traces/runs/ollama_strategy.jsonl --fail-on-silent-fallback
```

Hybrid smoke:

```powershell
.\.venv\Scripts\python.exe -m civrealm.civ_team.run_team --mode hybrid --max-turns 20 --trace-out traces/runs/hybrid.jsonl --fail-on-silent-fallback
```

Validate a saved trace manually:

```powershell
.\.venv\Scripts\python.exe -m civrealm.civ_team.runtime.observability.smoke_validator --trace traces/runs/hybrid.jsonl --expect-source tensor_policy --expect-goal-source llm
```
