# CivTeam Architecture Audit

This audit states the thesis of the system, the reason each package layer
exists, and the source-file boundaries that keep CivTeam from becoming agent
bloat.

## Thesis

CivTeam is a hierarchical, legality-first multi-agent controller for Freeciv.
The LLM side should reason about strategic semantics, diplomacy, and rare
ambiguous choices. The tensor/heuristic side should own high-frequency
environment actions. Both sides only intersect through explicit contracts:
blackboard state, narrow subagent reports, proposal metadata, and arbiter
fusion.

The architecture optimizes for:

- Grounding: every final action must be in the env legal-action set.
- Ownership: each role owns a unique game surface unless a documented
  intersection says otherwise.
- Low compute: smaller LLM swarm calls use tools and memory rather than larger
  prompts everywhere.
- Traceability: every selected action records source, ownership, fusion,
  legal proof, memory, and subagent context.
- Trainability: live traces can become offline datasets before expensive PPO or
  Freeciv rollouts.

## Research Basis

- [SayCan](https://arxiv.org/abs/2204.01691): combine language intent with
  grounded affordance.
- [OpenAI Swarm](https://github.com/openai/swarm): lightweight agents, tools,
  handoffs, and local state.
- [ReAct](https://arxiv.org/abs/2210.03629): observe/tool/act loops.
- [Reflexion](https://arxiv.org/abs/2303.11366): memory improves later
  decisions without immediate weight updates.
- [CICERO](https://www.mit.edu/~gfarina/2022/cicero/): separate strategic
  reasoning, dialogue, and game-grounded action.
- [FeUdal Networks](https://arxiv.org/abs/1703.01161): manager/worker
  separation across time scales.
- [MAPPO](https://arxiv.org/abs/2103.01955), [VDN](https://arxiv.org/abs/1706.05296),
  and [QMIX](https://jmlr.org/papers/v21/20-081.html): centralized information
  can support decentralized role execution.

## Core Package

| File | Purpose |
|---|---|
| `__init__.py` | Public lazy package exports for `CivTeam`, `Arbiter`, `Coordinator`, and blackboard types. |
| `civ_team.py` | Env-facing `BaseAgent`; owns the act loop, role assembly, tracing, and final env tuple. |
| `blackboard.py` | Shared state, metrics, memory, subagent reports, sticky action tracking, and trace records. |
| `coordinator.py` | Calls roles, enforces ownership, suppresses duplicate actor plans, and collects proposals. |
| `arbiter.py` | Picks one proposal per env step using role base priority plus fusion scoring. |
| `interaction.py` | Normalizes LLM/tensor/heuristic outputs into legal `ActionDecision` and `Proposal` objects. |
| `ownership.py` | Declares which role owns each game surface and rejects cross-domain action proposals. |
| `fusion.py` | SayCan-style score combining affordance, goals, safety, relations, source reliability, urgency, and compute cost. |
| `foreign_relations.py` | Converts visible Freeciv observations into opponent belief, threat, trust, stance, and diplomacy grounding. |
| `memory.py` | Namespaced stateful memory with first-writer ownership and overwrite guards. |
| `narration.py` | Neutral scribe that translates structured traces into unbiased natural-language summaries. |
| `agent_bridge.py` | Records what shared LLM/advisor state a tensor policy saw before selecting an action. |
| `state_summary.py` | Adapts raw Freeciv and `LLMWrapper` observation/action dialects into role-friendly helpers. |
| `smoke_validator.py` | Validates JSONL trace legality, source attribution, goal-source metrics, and tuple round-trip shape. |
| `run_team.py` | CLI smoke runner with trace output, turn/step caps, and Ollama model overrides. |

## Architecture Contracts

| File | Purpose |
|---|---|
| `architecture/identity.py` | Shared civilization identity used by memory, council offices, and future live LLM prompts. |
| `architecture/ecosystem.py` | Multiagent office ecosystem: separated jurisdictions, macro-only voting, tensor executor handoffs, and succession. |
| `architecture/council_router.py` | Runtime bridge that routes live `GoalVector` replans through council votes and records macro handoffs. |
| `architecture/agent_design.py` | Registry of LLM, tensor, advisor, and system agents plus purpose/training/effectiveness tests. |
| `architecture/ownership.py` | Role ownership and allowed intersection contracts. |
| `architecture/information_flow.py` | Typed information channels for upward state flow and auditable reads. |
| `architecture/handoff.py` | Directed responsibility-transfer ledger between agents, arbiters, and env boundary. |

## Roles

| File | Purpose |
|---|---|
| `roles/__init__.py` | Role package exports. |
| `roles/base.py` | `RoleContext`, role interface, and legal-action helper utilities. |
| `roles/strategist.py` | Manager role that writes `GoalVector`; emits no env actions. |
| `roles/advisors.py` | Non-acting small planner agents: threat, settlement, defense, research, economy, city plan, and budget reports. |
| `roles/diplomat.py` | Owns diplomacy controllers; grounds LLM choices against relation/game-theory safety. |
| `roles/military.py` | Owns combat units and optional tensor unit policy calls. |
| `roles/engineer.py` | Owns settlers, workers, explorers, caravans, and infrastructure units. |
| `roles/governor.py` | Owns city production and optional tensor city policy calls. |
| `roles/science.py` | Owns technology choices through LLM or goal-following heuristic. |
| `roles/economy.py` | Owns government/tax-rate changes and avoids no-op churn. |
| `roles/utility.py` | Last-resort fallback for useful unclaimed legal actions. |

## LLM Layer

| File | Purpose |
|---|---|
| `llm/__init__.py` | LLM package exports. |
| `llm/ollama_client.py` | Minimal stdlib Ollama `/api/chat` JSON client. |
| `llm/budget.py` | Low-compute routing, call budgets, cooldowns, and tiny/swarm model defaults. |
| `llm/cache.py` | Lightweight deterministic cache for repeated LLM choices. |
| `llm/swarm_runtime.py` | Repo-native Swarm semantics: agent specs, subagent calls, tools, handoffs, prompt context. |
| `llm/tools.py` | Read-only tools over game state, goals, relations, reports, memory, and events. |
| `llm/memory_reflector.py` | Local-LLM natural-language persona memory processor with shared identity, declared divergence axes, grounding, and text fallback. |
| `llm/resource_profile.py` | Low-VRAM Ollama profile helpers for small quantized test models. |
| `llm/strategist_adapter.py` | Ollama Strategist adapter that returns `GoalVector`. |
| `llm/diplomat_adapter.py` | Ollama Diplomat adapter that picks one exact legal diplomacy action. |
| `llm/science_adapter.py` | Ollama Science adapter that picks one exact legal tech. |
| `llm/critic.py` | Optional proposal critic for tight arbiter decisions only. |
| `llm/async_strategist.py` | Background strategist wrapper to avoid blocking every env step. |

## Tensor Layer

| File | Purpose |
|---|---|
| `nn/__init__.py` | Tensor policy package exports. |
| `nn/action_embedder.py` | Hash/token action text encoder and action scorer. |
| `nn/encoder.py` | Compact shared state encoder for simple role policies. |
| `nn/set_transformer.py` | Entity-set encoder over units, cities, and other civ objects. |
| `nn/goal_conditioning.py` | Goal-conditioned policy used by PPO and live tensor role calls. |
| `nn/policies.py` | Role-specific tensor policy heads. |
| `nn/train.py` | Lightweight REINFORCE-style trainer for quick single-role experiments. |

## Training And Evaluation

| File | Purpose |
|---|---|
| `train/__init__.py` | Lazy training exports so offline helpers do not import Freeciv during collection. |
| `train/ppo.py` | PPO update logic for goal-conditioned role policies. |
| `train/curriculum_runner.py` | Role curriculum loop over minitasks and custom minigames. |
| `train/trace_dataset.py` | JSONL trace-to-feature dataset for offline distillation. |
| `train/offline_distill.py` | Tiny supervised source/role prior from traces. |
| `train/jax_replay.py` | Optional JAX/NumPy replay batches and GAE math for offline speedups. |
| `train/league.py` | Self-play/evaluation loop for scenario populations. |
| `train/arena_executor.py` | Low-compute quest-conditioned executor trainer for arena tensor roles. |
| `train/arena_training_program.py` | Bundles low-compute executor training across engineer, governor, and military role plans. |
| `train/workflow_memory.py` | Contextual bandit memory over doctrines with optional local-LLM persona reflection. |
| `validation/workflow_learning.py` | Repeated controlled scenario runner for objective learning and memory mutation. |
| `validation/arena_population.py` | Arena population league that ranks styles by objective reward. |
| `validation/persona_divergence.py` | Validates that different persona memories create distinct council policies over the same scenario. |
| `validation/workflow_scenarios.py` | Outcome-based controlled workflow suite across arena and extracted Freeciv slices. |
| `envs/__init__.py` | Lazy training env exports. |
| `envs/role_env.py` | Role-filtered Freeciv minitask wrapper. |
| `envs/role_curriculum.py` | Role-to-minitask curriculum mappings and stages. |
| `envs/custom_minigames.py` | Registry of custom minigame specs and reward/done functions. |
| `envs/civ_arena.py` | Small two-civ Markov-game arena for low-compute role/inter-civ interaction tests. |
| `envs/civ_arena_training.py` | Gym wrappers for role and brain-level training in the arena. |
| `envs/quests.py` | Objective reward surfaces that separate mission reward from raw civ score. |
| `envs/extracted_freeciv.py` | Offline env built from real Freeciv decision slices. |
| `benchmarks/__init__.py` | Benchmark package exports. |
| `benchmarks/scenarios.py` | Named team construction scenarios. |
| `benchmarks/metrics.py` | Per-episode metric aggregation. |
| `benchmarks/suite.py` | Scenario benchmark runner. |
| `benchmarks/run_benchmark.py` | Benchmark CLI. |
| `coord/__init__.py` | Advanced coordination package exports. |
| `coord/learned_arbiter.py` | Optional learned arbiter baseline over proposal features. |

## Anti-Bloat Guardrails

The test suite now enforces:

- Every `src/civrealm/civ_team/**/*.py` file has a module-purpose docstring.
- No generated Python artifacts are tracked under `src/civrealm/civ_team`.
- Large modules over 200 lines must be explicitly allow-listed as real
  architectural boundaries.

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_module_purpose.py
```

## Current Validation

Local, non-compute validation:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team
.\.venv\Scripts\python.exe -m civrealm.civ_team.runtime.observability.smoke_validator --trace traces\diagnostics\synthetic_interaction.jsonl --expect-source tensor_policy --expect-goal-source llm
.\.venv\Scripts\python.exe -m compileall -q src\civrealm\civ_team tests\civ_team
```

Live validation still requires the Freeciv service/Docker and is covered by the
runbook smoke commands.

## Mock Interaction Harness

`tests/civ_team/test_mock_agent_environment.py` provides a deterministic
Freeciv-shaped environment that is intentionally smaller than the real server
but exercises the same CivTeam boundaries:

- Strategist uses an LLM adapter with a fake JSON client and writes goals.
- Strategist, Diplomat, and Science build swarm contexts and call planner
  subagents.
- Small planners publish `subagent_reports` without emitting env actions.
- Diplomat and Science return exact legal LLM actions.
- Governor uses a tensor-policy stub and receives goals, city plans, fronts,
  memory namespaces, and subagent reports through `RoleContext`.
- The mock env asserts every emitted `(ctrl_type, actor_id, action_name)` is
  legal before accepting it.
- The trace is validated with `smoke_validator` and serialized as JSONL-shaped
  records for replay/training.

This test is the fastest end-to-end proof that the agents interact through the
intended contracts even when Docker, Freeciv, and Ollama are not available.
