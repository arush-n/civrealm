# CivTeam Dynamic LLM/Tensor Multiagent Plan

## Objective
Make CivTeam a dynamic government-like multiagent system that can role-play,
delegate, learn, and execute well without sacrificing Freeciv performance.

The control contract stays fixed:

```text
shared civilization state
  -> leader/cabinet routing
  -> recipient-scoped context
  -> agent-local state + office persona
  -> LLM decision or tensor executor
  -> legal (ctrl_type, actor_id, action_name)
```

Role-play is allowed to affect preferences, explanations, delegation, and
long-term planning. It is not allowed to bypass legality, ownership, source
governance, or performance benchmarks.

## Research Grounding
- Feudal RL: high-level managers reduce lower-level search by passing intent.
- Options framework: higher layers choose temporally abstract subskills while
  executors still choose primitive actions.
- ReAct: agents should decide whether to think, use tools/subagents, or act.
- Generative Agents: memory, planning, and reflection must be explicit.
- Game theory: repeated-game reciprocity, deterrence, and incentive alignment
  should shape diplomacy/council behavior.

## Step 1: Wire Agent State Into Decisions
Implementation:
- LLM prompts receive `agent_state`, `office_persona`, scoped government context,
  and delegation plan.
- Tensor executor features receive the acting role's local state and scoped
  context summary.

Acceptance:
- Trace records include `agent_state`.
- LLM prompt tests prove agent state/persona appear in prompt context.
- Tensor feature tests prove feature vectors change when agent-local state changes.

## Step 2: Add Office Persona Without Breaking Role Contracts
Implementation:
- Reuse `EcosystemState.holders`.
- Project office holders into per-role `RolePersona` objects.
- Keep persona as preference/voice/risk input, not an action authority.

Acceptance:
- Every LLM/tensor/advisor role maps to a stable office/persona.
- Succession changes persona while civilization identity remains stable.

## Step 3: Learn Delegation
Implementation:
- Log `(agent_state, context_slice, delegation_plan, selected_subagents, outcome)`.
- Add a lightweight delegation dataset builder.
- Later train a small classifier/ranker to replace rule thresholds.

Acceptance:
- Delegation examples are extractable from traces.
- `delegate` vs `process_self` can be evaluated by outcome metrics.

## Step 4: Add Real Performance Benchmarks
Implementation:
- Maintain scoreboard metrics: cities, population, tech count, survival, score,
  fallback rate, illegal rate, idle rate, and source distribution.
- Compare `heuristic`, `bc_executor`, `hybrid`, and `government_hybrid`.

Acceptance:
- Benchmarks produce JSON summaries suitable for regression comparison.
- No claim of "better than human" is made without human-trace or human-baseline data.

## Step 5: Improve Tensor Hands
Implementation:
- Behavior-clone heuristics and strong traces first.
- Fine-tune role policies on extracted/minigame tasks.
- Feed scoped context and agent-local state into the executor feature vector.

Acceptance:
- Tensor policy decisions stay legal.
- Tensor action quality beats heuristic on at least one controlled role minigame.

## Step 6: Outcome-Backed LLM Strategy Memory
Implementation:
- Store natural-language and structured reflections from actual outcomes.
- Retrieve memories by phase, department, agent, and doctrine.
- Let office/persona history diverge intentionally while shared identity remains stable.

Acceptance:
- A repeated scenario changes strategy/delegation after memory updates.
- The trace shows which memory records influenced the decision.

## Implementation Status
| Step | Current Status | Next Proof |
|---|---|---|
| 1. Agent state into decisions | LLM prompts and tensor features consume agent-local state and scoped context. | Live trace proves different local state changes prompt/features. |
| 2. Office persona | Runtime roles project from `EcosystemState` holders into bounded personas. | Succession/persona changes appear in prompt context without changing role ownership. |
| 3. Delegation learning | Delegation examples can be extracted from traces. | Train/evaluate a small delegation policy against trace examples. |
| 4. Benchmarks | Benchmark metrics track source/fallback/government counters. | Run heuristic vs BC/government hybrid under the same scenario. |
| 5. Tensor hands | BC executor checkpoint refreshed for agent-state features. | Controlled role minigame beats heuristic on at least one metric. |
| 6. LLM memory | Per-agent reward-backed outcome memory writes on `observe_reward`. | Repeated scenario shows changed strategy/delegation due to retrieved memories. |

## Latest Low-Compute Validation

Artifacts:
- `traces/runs/government_hybrid/fresh_hybrid_llm_tensor_2b_5t.jsonl`: live hybrid trace with
  `goal_source.llm=1`, `source_action.tensor_policy=27`, learned delegation, and
  no smoke-validator errors.
- `ckpts/civ_team/executor_bc_agent_state.pt`: refreshed behavior-cloned
  executor checkpoint using the current 83-feature runtime schema.
- `traces/training/bc/fresh_heuristic_bc_report.json`: BC report from 35 fresh heuristic
  teacher examples; category accuracy `0.886`, validation category accuracy
  `1.0`, action accuracy `0.514`.
- `traces/training/bc/fresh_hybrid_bc_tensor_report.json`: tensor self-train candidate from
  27 hybrid tensor examples; not promoted because action/category accuracy is
  weaker than the heuristic-teacher checkpoint.
- `ckpts/civ_team/delegation_policy_hybrid.json`: candidate delegation policy
  from summary-level learned-delegation traces. This is a sanity artifact only;
  one example is not enough to replace the default delegation checkpoint.
- `traces/benchmarks/promoted/docker_4civ_comparison_10t_summary.json`: 4-civ Docker comparison over
  10 turns.

4-civ comparison:

| Mode | Actions | Sources | Own Cities | Own Units | Fallback Audit |
|---|---:|---|---:|---:|---|
| `heuristic` | 75 | `heuristic=75` | 2 | 3 | pass |
| `bc_executor` | 70 | `tensor_policy=70` | 2 | 4 | pass |
| `government_hybrid` | 75 | `tensor_policy=66`, `llm=9` | 2 | 4 | pass |

Current interpretation:
- The tensor executor now loads and acts through the current feature schema.
- `prefer_model` source governance filters complex heuristic proposals when
  tensor/LLM alternatives exist.
- `government_hybrid` is the first mode in this run that shows both LLM action
  ownership and tensor executor ownership in the same 4-civ Docker test.
- The BC executor still needs more teacher diversity before claiming strength
  over heuristics; this run proves routing/loading/legality, not superiority.

Advisor/scheduler contract:
- Coordinator-level advisors are cheap shared-state compressors and should
  publish every turn for traceability and tensor context.
- LLM swarm subagent calls remain selective through agent-local delegation, so
  prompt context is scoped even when the blackboard has broader advisor state.
- E2E source-governance tests use `government_hybrid` as the current green-path
  model-backed trace. Older `hybrid` traces that contain heuristic executor
  fallback are treated as useful historical evidence, not promotion evidence.

## Dense LLM Interaction Mode

Purpose:
- Validate LLM-to-LLM and LLM-to-tensor interaction directly instead of only
  validating low-compute/default scheduling.

Runtime controls:
- `CIVTEAM_LLM_EVERY_STEP=1`
- `python -m civrealm.civ_team.run_team --mode government_hybrid --llm-every-step`
- `python -m civrealm.civ_team.validation.live_multiciv --mode government_hybrid --llm-every-step`

Semantics:
- Strategist uses synchronous replanning with `strategist_replan_every=0`.
- LLM budget cooldowns are disabled for dense interaction tests.
- Diplomat/science adapter cache hits are bypassed, so repeated equivalent
  legal surfaces still call the local LLM.
- Action LLMs are still legality-gated: diplomat/science call every eligible
  diplomacy/tech surface, not on turns where their Freeciv ctrl type is absent.

Proof:
- `tests/civ_team/test_llm_every_step.py` keeps the same Freeciv turn across
  three env decision surfaces and proves:
  - `llm.call.strategist == 3`
  - repeated identical science legal actions call the LLM twice
  - diplomat calls once on the diplomacy surface
  - selected actions are all source `llm`

Current suite status:
- `tests/civ_team`: `230 passed`.

## LLM Gameplay Grounding

Purpose:
- Let small local LLMs think frequently without allowing abstract language to
  become weak executable strategy.
- Preserve the LLM's strategic intent, then ground it against visible Freeciv
  affordances before tensor executors consume the `GoalVector`.

Runtime semantics:
- Strategist output still passes through early-game opening logic and emergent
  directives.
- Final `GoalVector` grounding clamps obvious small-model drift:
  - early safe bootstrap raises expansion when settlers/city growth are
    available;
  - visible threats raise military/defense and reduce unsafe expansion;
  - diplomacy is capped when no diplomacy/player action surface exists;
  - abstract focus terms such as `legal_treaty`, `peacekeeping`, or `territory`
    are replaced with concrete Freeciv tech/build priorities.
- Grounding writes `goal_grounding.*` metrics and a blackboard memory record so
  traces show when the LLM goal was corrected for gameplay.

Proof:
- `tests/civ_team/test_goal_grounding.py` verifies abstract diplomacy-heavy LLM
  output becomes an expansion command in the safe opening and a defense command
  under visible threat.
- The full `tests/civ_team` suite passes with `230 passed`.

## Backend Contract Fixes

Fixed:
- `OllamaClient.is_available()` is now an actual `OllamaClient` method and
  probes `/api/tags`.
- Async strategist cache keys now include legal-action surfaces, observation
  entity ids, goal slices, fronts, and foreign-relation pressure instead of
  only coarse turn/entity counts.
- Async strategist workers receive a copied `RoleContext` and copied
  `TeamBlackboard` state, so background prompt construction cannot mutate the
  live game context.

Proof:
- `tests/civ_team/test_ollama_config.py` verifies the availability probe,
  cache-key sensitivity to legal actions and diplomacy pressure, and async
  snapshot isolation.

## Public Orchestrator Thought Logs

Purpose:
- Show what the civilization publicly considered each env step without exposing
  hidden model chain-of-thought.
- Keep this separate from action traces so users can inspect the LLM/government
  narrative without reading full JSON action records.

Runtime controls:
- `--thought-log-out traces/runs/public_thought.jsonl`
- `--print-thoughts`
- Works in both `run_team` and `validation.live_multiciv`.

Each public thought row includes:
- Environment summary and phase.
- Goal weights, leader agenda, doctrine, and selected delegations.
- Per-step LLM call deltas.
- LLM goal-grounding deltas and correction reasons.
- Selected env action role/source.
- Growth state against base AI civilizations.
- Memory snapshot size/namespaces.
- `chain_of_thought_exposed=false`.

Fresh live proof:
- Command shape: `validation.live_multiciv --mode government_hybrid --llm-every-step --source-policy prefer_model --civs 4 --max-steps 8`.
- Artifacts:
  - `traces/runs/government_hybrid/public_thought_4civ_8step.jsonl`
  - `traces/runs/government_hybrid/public_thought_4civ_actions_8step.jsonl`
  - `traces/runs/government_hybrid/public_thought_4civ_growth_8step.json`
- Result: 4 civilizations observed, 3 base AI civs observed, 8 legal actions,
  `tensor_policy=7`, `llm=1`, `llm.call.strategist=8`,
  `llm.call.science=3`, `goal_source.llm=8`.
- Growth evidence: the controlled civ founded one city on step 1 and ended the
  8-step smoke with 1 city and 4 units.

Operational note:
- Dense `--llm-every-step` mode is intentionally expensive. A 23-step 2B run
  produced valid thought rows but exceeded the six-minute command timeout.
  Longer skill benchmarks should use selective LLM scheduling or a smaller
  model unless the goal is specifically to stress LLM interaction frequency.

## Longer Teacher-Trace And Promotion Gate

Canonical cleanup pass:

- Canonical teacher set: the three 100-step anti-backtrack heuristic traces in
  `traces/training/teacher/`.
- New candidate checkpoint:
  `ckpts/civ_team/executor_bc_canonical_antibacktrack.pt`.
- Offline report:
  `traces/training/bc/bc_executor_canonical_antibacktrack_report.json`.
- Three-seed live summary:
  `traces/benchmarks/promoted/canonical_bc_smoke_3seed_summary.json`.
- Promotion report:
  `traces/training/bc/bc_executor_canonical_antibacktrack_3seed_promotion_report.json`.

Result:

- Offline examples: `197`
- Action accuracy: `0.640`
- Category accuracy: `0.914`
- Validation examples: `39`
- Validation action accuracy: `0.564`
- Validation category accuracy: `0.872`
- Three-seed live smoke: `bc_executor` matched heuristic at 2 cities and 3
  units on seeds 404, 505, and 606, with `tensor_policy=69` and no heuristic
  actions.
- Promotion: rejected because the candidate matched but did not improve live
  growth over the heuristic baseline. This is intentionally stricter than
  no-regression.

Historical superseded candidate:

- The earlier long-teacher BC candidate had stronger offline metrics, but its
  live growth regressed versus the then-current BC baseline on own units.
- Keep that result as a warning: high offline imitation score is insufficient
  unless live improvement and source-ownership gates also pass.

Outcome-relabeling attempt:

- Added training-time objective relabeling from the quest reward surface. This
  does not hardcode runtime actions; it only changes supervised labels when a
  legal candidate clearly better serves the declared objective.
- `peaceful_expansion` v2 relabeled 46/197 examples and fixed the initial
  settler regression, but still only matched heuristic live growth.
- `peaceful_expansion` v3 added active-worker and anti-Coinage mechanics, but
  regressed to 1 city on the 25-step seed-707 smoke.
- Current conclusion: relabeling is useful for diagnostics and target shaping,
  but it is not enough to promote a stronger executor. The next improvement
  needs either better teacher traces that already show third-city timing or
  PPO/arena rollouts optimizing the expansion reward directly.

Arena reward-training pass:

- Added full-civ arena evaluation for trained role policies, so a learned
  executor is scored inside a complete civilization rather than only in an
  isolated role wrapper.
- Engineer reward training on `settler_race/peaceful_expansion` increased
  full-civ quest reward from `11.07` to `15.14`, mainly by choosing
  `settle_city` more often.
- Governor reward training increased full-civ quest reward from `11.07` to
  `21.22`, mainly by replacing passive `grow_city` choices with
  `build_settler`, `build_unit`, and timed growth.
- Artifact:
  `traces/training/arena_executor_peaceful_expansion_summary.json`.
- Decision: reward-trained arena policies are useful learning signal, but they
  are not Freeciv executor checkpoints. Use them to guide stronger live teacher
  collection or initialize PPO; do not promote them directly into live control.

Arena-prior BC bridge:

- Added `arena_preference_prior.py`, a training-only bridge that converts
  reward-positive arena action preferences into soft Freeciv legal-action
  relabeling priors. This keeps the arena signal out of runtime control while
  still letting BC learn from reward evidence.
- New checkpoint:
  `ckpts/civ_team/executor_bc_peaceful_expansion_arena_prior.pt`.
- Offline report:
  `traces/training/bc/bc_executor_peaceful_expansion_arena_prior_report.json`.
- Three-seed live smoke:
  `traces/benchmarks/arena_prior_bc_smoke/arena_prior_bc_3seed_smoke_summary.json`.
- Result: the checkpoint loaded successfully and controlled all 69 matched-seed
  decisions through `tensor_policy`; it matched the heuristic teacher at 2
  cities, 3 units, and score 1 over seeds 707, 808, and 909. It is therefore a
  valid tensor-control artifact, but not promoted because live growth did not
  improve.

This is the intended behavior: high offline imitation score is not enough to
replace a runtime default unless the candidate also passes live improvement
criteria.

## PPO Smoke

Artifacts:
- `traces/training/ppo_smoke_engineer_report.json`
- `ckpts/civ_team/ppo_smoke/engineer_engineer_ppo_smoke.pt`

Result:
- One bounded engineer PPO stage ran on `development_build_city`.
- Collected PPO samples: `21`
- Mean reward: `0.410`
- KL: `0.0013`
- Entropy: `2.135`
- Checkpoint written.

Interpretation:
- PPO plumbing works and can checkpoint under the current role/team wrapper.
- This is not a policy-quality result; it is a training-path smoke. Real PPO
  should start after the BC promotion gate has a stable teacher-backed executor.
