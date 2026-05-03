# CivRealm Runbook (Windows)

This runbook gives exact commands for service control, single-player, multiplayer, parallel Ray demo, and training bootstrap.

## 1) Environment Setup

Preferred: Python 3.11 for Ray/parallel runs.

- Create env:
  py -3.11 -m venv .venv311
- Activate env (PowerShell):
  .\.venv311\Scripts\Activate.ps1
- Install project:
  python -m pip install --upgrade pip
  python -m pip install -e .

## 2) Freeciv Service Start/Stop

- Start service (download/pull image as needed):
  python -c "from civrealm.freeciv.build_server import build_freeciv_web_service; build_freeciv_web_service()"

- Verify service:
  docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
  Open in browser: http://localhost:8080

- Stop service:
  python -c "from civrealm.freeciv.build_server import stop_freeciv_web_service; stop_freeciv_web_service()"

## 3) Single-Player Demo

- Short run:
  test_civrealm --max_turns=3

Expected output:
- Reset with port: 6001
- Step logs with action, reward, terminated/truncated flags
- game results dictionary at end

## 4) Multiplayer Demo (Two Agents)

Terminal A:
- test_civrealm --minp=2 --username=myagent --client_port=6001 --max_turns=2

Terminal B:
- test_civrealm --username=myagent1 --client_port=6001 --max_turns=2

Expected output:
- Both clients show Reset with port: 6001
- Both clients print step logs
- Both clients print final game results

## 5) Parallel Ray Demo

Run with Python 3.11 env:
- python -m civrealm.random_game_parallel

Notes:
- Ray startup is configured CPU-only in this repo to avoid Windows GPU autodetect failures.
- You should see interleaved logs like:
  Env ID: 0, turn: ..., action: ...
  Env ID: 1, turn: ..., action: ...

## 6) Training Bootstrap

This repository provides environments/runners. Full PPO training baseline is in civrealm-tensor-baseline.

Bootstrap steps:
- Ensure Python 3.11 env and Freeciv service running
- Clone baseline repo and install:
  pip install -e .
- Start training from baseline examples (fullgame/minitask)

## 7) CivTeam Smoke And Low-Compute Checks

Architecture contract:
- See `docs/advanced_materials/civ_team/runtime/interaction_contracts.md` for role
  ownership, proposal semantics, tool-like action boundaries, sticky action
  rules, fallback behavior, and observability contracts.
- See `docs/advanced_materials/civ_team/runtime/agentic_framework_review.md` for the
  decision to keep heavyweight agent frameworks outside the per-step game loop.
- See `docs/advanced_materials/civ_team/architecture/game_theory_configuration.md` for the
  game-theoretic configuration of LLM roles, tensor roles, arbitration,
  centralized training, and policy populations.
- See `docs/advanced_materials/civ_team/strategy/low_compute_llm_strategy.md` for the
  low-powered local LLM budget, model-routing, caching, and distillation plan.
- See `docs/advanced_materials/civ_team/architecture/hierarchical_interaction_framework.md`
  for role ownership, upward-only advisor state, proposal fusion math, and
  low-compute trace distillation.
- See `docs/advanced_materials/civ_team/architecture/design_theory_and_proofs.md` for the
  mathematical proof sketches and research references behind these contracts.
- See `docs/advanced_materials/civ_team/validation/architecture_audit.md` for the current
  source-module purpose inventory and anti-bloat guardrails.
- Quest/objective validation now separates raw score from mission reward. Use
  `--objective-id peaceful_expansion` to reward city growth through settlement
  while penalizing unsupported aggression.
- Persona memory validation can use a local Ollama model to turn grounded
  episode facts into evolving council memories. These memories are still stored
  beside structured facts so they remain auditable.
- See `proof_of_concepts/civ_team_minigames/` for registry-backed minigame
  proof-of-concepts and acceptance specs.

Ollama default:
- Base Ollama config defaults to `qwen3.5:2b`.
- Swarm LLM agents (`strategist`, `diplomat`, `science`) default to the faster
  `CIVTEAM_OLLAMA_SWARM_MODEL`, currently `qwen3.5:0.8b`.
- Pull it once if needed:
  ollama pull qwen3.5:2b
  ollama pull qwen3.5:0.8b
- For the cheapest smoke path, override the swarm model per run:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.run_team --mode ollama_strategist --max-turns 20 --ollama-swarm-model qwen3.5:0.8b --trace-out traces/ollama_tiny.jsonl
- If the tiny model produces frequent `fallback.invalid_llm`, raise
  `CIVTEAM_OLLAMA_SWARM_MODEL` to `qwen3.5:2b` for quality benchmarks.

Validated live heuristic smoke:
- Set `fc_args["max_turns"] = 50`
- Wrap `gymnasium.make("civrealm/FreecivBase-v0")` with `LLMWrapper`
- Use `build_team("heuristic")`
- Expected: the run advances through turns and truncates at the turn cap with non-empty `env.get_game_results()`

Low-compute regression tests:
- These do not start Docker, Freeciv, Ollama, or training.
- Run only the CivTeam control-flow and interaction tests:
  .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_team_control_flow.py tests\civ_team\test_interaction_contracts.py

Why `-o addopts=` is used:
- The repo-level pytest config fans out into the full integration suite with many workers.
- For focused unit tests, override `addopts` so the command stays local and fast.

Current covered regressions:
- Sticky city/government/tech/player/diplomacy actions are not repeated in the same turn.
- Persistent unit orders like `build road` are remembered for the rest of the turn.
- Utility fallback skips noisy `player`, `gov`, and `dipl` actions.
- Diplomat skips chat and avoids treaty-clause removal churn.
- Economy skips current tax rates and avoids pointless Anarchy fallbacks.
- LLM/tensor/heuristic proposals preserve `source` metadata.
- Chosen actions record JSONL trace rows with legal-action proof.
- Invalid LLM/tensor outputs bump fallback metrics and visibly fall back.
- Custom minigame IDs, reward/done functions, and curriculum wiring validate
  without Docker or Freeciv.
- Low-compute LLM budget rules skip oversized prompts before network calls and
  distinguish intentional budget skips from invalid LLM fallbacks.
- Foreign-relation grounding refreshes compact per-civilization threat/trust
  state from live observations and prevents legal-but-ungrounded diplomacy
  choices from reaching the arbiter.
- Ownership contracts prevent roles from grabbing another role's env domain,
  while advisor sub-agents write only upward blackboard summaries.
- Small planner subagents (`settlement_planner`, `defense_planner`,
  `research_planner`, `economy_planner`) publish narrow reports and can be
  called by larger swarm agents without emitting env actions.
- Arbiter fusion records source reliability, affordance, safety, relation,
  urgency, and compute-cost breakdowns for every selected proposal.
- Offline trace datasets and optional JAX/NumPy replay batches validate the
  training architecture without launching Freeciv.
- Env contract checks verify that `LLMWrapper.reset()` forwards `seed`,
  `options`, `client_port`, and minitask kwargs, and that initialized
  `TurnManager.action_space` can be read without tuple-unpacking errors.
- Quest rewards keep objectives from collapsing into generic score maximization:
  `peaceful_expansion` prefers settlement growth over conquest.
- Local-LLM persona memories are grounded against sim facts; unsupported
  conquest language, fractional city claims, overlong memories, and repeated
  near-duplicate memories are visibly rewritten with audit flags rather than
  silently stored.
- Persona memories share the `ada_compact` civilization identity and diverge
  only through declared council axes such as frontier growth, security, or
  trade. Stored `memory_text` is natural language; schema-like labels and
  objective IDs are rewritten before retrieval.
- Multiagent ecosystem checks model the civ as separated offices: LLM council
  roles vote only on macro doctrine, advisors keep narrow reports, tensor
  executors receive handoffs but do not vote, and office holders can age out
  without replacing the shared civ identity.

Interaction trace smoke commands:
- Heuristic:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.run_team --mode heuristic --max-turns 50 --trace-out traces/heuristic.jsonl --fail-on-silent-fallback
- Ollama strategist:
  curl http://localhost:11434/api/tags
  .\.venv\Scripts\python.exe -m civrealm.civ_team.run_team --mode ollama_strategist --max-turns 20 --trace-out traces/ollama_strategy.jsonl --fail-on-silent-fallback
- Hybrid:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.run_team --mode hybrid --max-turns 20 --trace-out traces/hybrid.jsonl --fail-on-silent-fallback
- Manual validator:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.smoke_validator --trace traces/hybrid.jsonl --expect-source tensor_policy --expect-goal-source llm

Objective and persona-memory probes:
- Peaceful expansion without LLM memory:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.validation.workflow_learning --scenario-id settler_race --opponent-style balanced --objective-id peaceful_expansion --episodes 10 --turns 10 --out traces/engine_peaceful_expansion_quest.json --reflection-out traces/engine_peaceful_expansion_reflection_memory.jsonl
- Peaceful expansion with the smallest local persona-memory model:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.validation.workflow_learning --scenario-id settler_race --opponent-style balanced --objective-id peaceful_expansion --episodes 8 --turns 10 --llm-memory --memory-model qwen3.5:0.8b --memory-persona frontier_scribe --out traces/llm_persona_peaceful_expansion_learning_08b.json --reflection-out traces/llm_persona_peaceful_expansion_memory_08b.jsonl
- Persona divergence proof across council identities:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.validation.persona_divergence --scenario-id balanced_duel --objective-id peaceful_expansion --opponent-style balanced --episodes 4 --turns 8 --out traces/persona_divergence.json
- Lineage check: generated persona memories include `lineage_before` and
  `lineage_after`, proving later reflections can read prior council history.

Arena tensor executor and population tests:
- Train a cheap quest-conditioned executor baseline for one tensor role:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.train.arena_executor --role engineer --scenario-id settler_race --objective-id peaceful_expansion --episodes 32 --turns 10 --out traces/arena_executor_engineer_peaceful_expansion.json
- Train a military executor under conquest pressure:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.train.arena_executor --role military --scenario-id border_war --objective-id conquest_expansion --teammate-style military --opponent-style balanced --episodes 48 --turns 8 --out traces/arena_executor_military_conquest_expansion.json
- Rank whole-civ styles by quest reward rather than raw score:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.validation.arena_population --scenario-id settler_race --objective-id peaceful_expansion --styles expansion,military,balanced,science,diplomacy --opponent-styles balanced,military --turns 10 --out traces/arena_population_peaceful_expansion.json
- Train the current low-compute tensor executor bundle:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.train.arena_training_program --episodes 20 --turns 8 --epsilon 0.20 --out traces/arena_training_program.json

Docker-backed sanity check:
- The compose file lives at `src/civrealm/configs/docker-compose.yaml`.
- Validate compose:
  docker compose -f src\civrealm\configs\docker-compose.yaml config --quiet
- Tiny live CivTeam smoke:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.run_team --mode heuristic --max-turns 2 --max-steps 80 --trace-out traces/docker_heuristic_2t_sanity.jsonl --fail-on-silent-fallback
- Four-civilization Docker growth run:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.validation.live_multiciv --mode heuristic --civs 4 --max-turns 20 --max-steps 1200 --trace-out traces/docker_multiciv_4civ_actions.jsonl --out traces/docker_multiciv_4civ_growth.json
  This configures one CivTeam-controlled civilization plus Freeciv AI fill to
  reach 4 total civilizations, then records per-turn player/score/city/unit
  growth, Freeciv scorelog deltas for every civ, and council/action-source
  evidence. Use `--growth-trace-out traces/docker_multiciv_growth_steps.jsonl`
  when you want partial progress preserved during longer runs.
- Strict model-action-only Docker run:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.validation.live_multiciv --mode trained --model-action-only --civs 4 --max-turns 20 --max-steps 1400 --trace-out traces/docker_multiciv_4civ_model_only_actions.jsonl --growth-trace-out traces/docker_multiciv_4civ_model_only_steps.jsonl --out traces/docker_multiciv_4civ_model_only_growth.json
  This still allows heuristic state summarizers/advisors, but filters env
  actions to `llm` and `tensor_policy` sources only. Validate with:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.smoke_validator --trace traces/docker_multiciv_4civ_model_only_actions.jsonl --expect-source tensor_policy --forbid-source heuristic --forbid-source utility --expect-goal-source llm
- Prefer-model orchestrator run:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.validation.live_multiciv --mode trained --source-policy prefer_model --civs 4 --max-turns 20 --max-steps 1400 --trace-out traces/docker_multiciv_4civ_prefer_model_actions.jsonl --growth-trace-out traces/docker_multiciv_4civ_prefer_model_steps.jsonl --out traces/docker_multiciv_4civ_prefer_model_growth.json
  This is the intended transition mode: tensor/LLM actions own complex
  decisions, while heuristics are allowed only on simple maintenance-only
  action surfaces.
- Warm-start tensor executors from heuristic teacher traces:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.train.behavior_clone_executor --trace traces/docker_multiciv_4civ_actions_20t.jsonl --teacher-source heuristic --role engineer --role governor --epochs 5 --out ckpts/civ_team/executor_bc.pt
  This trains the "hands" from legal heuristic demonstrations without launching
  Freeciv. Use it before PPO/self-play so model-only runs do not start from
  random action ranking.
- Stage-2 focused fourth-city/wonder continuation from model-owned live rows:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.train.stage2_trace_filter --glob "traces/runs/live_multiciv/*.json" --out traces/training/stage2_focus_dataset.jsonl --focused-only --focus-window-turns 10
  .\.venv\Scripts\python.exe -m civrealm.civ_team.train.behavior_clone_executor --trace traces/training/teacher/expansion_timing_teacher.jsonl --trace traces/training/teacher/governor_city_timing_teacher.jsonl --trace traces/training/teacher/live_third_city/teacher_third_city_20t_heuristic_seed616_240step_actions.jsonl --trace traces/training/teacher/live_third_city/teacher_third_city_20t_heuristic_seed717_240step_actions.jsonl --trace traces/training/teacher/live_third_city/teacher_third_city_20t_heuristic_seed818_240step_actions.jsonl --trace traces/training/teacher/stage2_fourth_city_wonder_timing_teacher_v9_non_micro.jsonl --trace traces/training/teacher/stage2_v10_pipeline_teacher.jsonl --trace traces/training/teacher/stage2_v10b_pipeline_non_micro_teacher.jsonl --trace traces/training/teacher/stage2_v10c_post_fourth_teacher.jsonl --trace traces/training/stage2_focus_dataset.jsonl --teacher-source expansion_timing_teacher --teacher-source stage2_expansion_timing_teacher --teacher-source stage2_city_timing_teacher --teacher-source tensor_policy --init-checkpoint ckpts/civ_team/executor_bc_agent_state.pt --feature-variant route_v7 --objective-id fourth_city_first_wonder --objective-relabel-margin 0.05 --category-balance-target 700 --validation-fraction 0.15 --stage-weight 3.0 --stage-focus-weight 5.0 --role engineer --role governor --epochs 4 --hidden-dim 96 --out ckpts/civ_team/executor_bc_stage2_focused_candidate.pt --report-out traces/training/bc/bc_stage2_focused_candidate_report.json
  The broad `stage2_dataset.jsonl` path is useful for diagnostics, but the
  default candidate path should use `--focused-only`; otherwise generic early
  actions from successful runs can drown out fourth-city routing, fourth-city
  production, and post-fourth-city wonder pressure.
  Diagnose fourth-settler latency before changing training targets:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.train.stage2_settler_latency --dataset traces/training/stage2_dataset.jsonl --out traces/diagnostics/stage2_settler_latency.json
  Current 11-run analysis: every qualifying run queued and completed a
  post-third-city settler; mean queue-to-complete is 6.8182 turns and max is
  11, so the proven outlier is route/founding lag after completion rather than
  raw production starvation.
  Latest live seed 616 timing agrees: city 3 and the post-third Settlers queue
  happen on turn 16, completion is turn 24, city 4 is turn 26,
  queue-to-complete is 8, and completion-to-fourth-city is 2. Use at least
  30 turns for a single-seed fourth-city diagnostic; a 22-turn cap truncates
  this candidate before the fourth city can land.
  Candidate-only 50-turn diagnostics reached city 4 in all three seeds:
  seed 616 reached 5 cities by turn 39, seed 717 reached 4 by turn 16, and
  seed 818 reached 4 by turn 46. These runs timed out before clean close, so
  they are not promotion evidence. They do isolate the remaining bottleneck:
  seed 818 had queue-to-complete 17 and buy production only around turn 42.
  Use `--teacher-source tensor_policy` for filtered live rows; otherwise the
  BC loader can ignore model-owned Stage-2 decisions and report too few or zero
  examples.
  Validate the focused candidate with governor/engineer controlled probes and
  settler-route replay before spending time on a long live gate.
- Stage-2 live gates should use explicit port isolation so a timed-out
  baseline does not poison the paired candidate run. The benchmark reserves
  explicit ports through the CivRealm allocator and retries pre-observation
  reset/server failures on the next port:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.validation.stage2_bc_benchmark --candidate-ckpt ckpts/civ_team/executor_bc_stage2_focused_candidate.pt --baseline-ckpt ckpts/civ_team/executor_bc_agent_state.pt --seed 616 --seed 717 --seed 818 --max-turns 50 --max-steps 300 --run-timeout-sec 660 --client-port-base 6300 --prefix stage2_focused_candidate_50t --out traces/diagnostics/stage2_focused_candidate_50t_gate.json
  Use `--stop-after-timeout` only for fail-fast debugging; by default timeout
  rows remain failures but the paired variant still runs. Live multiciv also
  flushes interaction trace deltas after each action/reward boundary, so
  timeout-killed runs preserve partial action evidence.
  If heartbeat reaches `close_done` and the per-run report exists, the
  Stage-2 benchmark treats a later parent timeout as process-cleanup noise and
  recovers the completed report with `post_report_process_timeout=true`.
  Current focused candidate status: controlled probes pass, and the
  instrumented seed 616 30-turn diagnostic reaches the fourth city on turn 26.
  The Stage-2 gate still requires repeated-seed evidence before promotion. The
  Stage-2 benchmark now falls back to `stage2_settler_timing` and
  `stage2_metrics`, so same-turn city-3 founding no longer hides
  `post_third_settler_queue_turn`. Timeout-recovered summaries also read these
  fields from the persisted action trace when `team_snapshot.trace` is absent.
  The gate hard-requires at least one
  candidate fourth-city seed by default and rejects third-city regression
  beyond two turns. Timeout rows include `action_summary` so partial gates expose
  selected/null action counts. If city counts disagree across reports, prefer
  the freshest advisor counts (`territory_plan`, `city_health_plan`,
  `logistics_plan`, `city_plans`) over a stale `environment_frame.facts.cities`
  row immediately after city founding. The deeper Stage-2 bottleneck is action
  economy: the `interaction_budget` advisor now publishes
  `action_economy_plan`; under `mode=expansion_output_bottleneck`, it sets
  `unit_micro_budget=0`, defers worker/recon engineer tensor agents, and
  exempts `settlement_executor` so legal city-founding remains model-owned.
  If `action_economy_plan.evidence.city_output_queue_wait=true`, there is no
  live city-production/settlement action surface; in that queue-wait state the
  runtime keeps recon deferred but allows `worker_infrastructure_executor`
  actions so the turn is spent improving food/shields instead of returning
  repeated null actions. Legal `city buy production` counts as a live
  city-output surface, so completion-buy opportunities are not treated as
  passive queue-wait turns. Active post-third-city Settlers queue state is also
  exposed through `city_health_plan.queued_settler` and tensor task-board
  evidence so governor policies can learn from queue age and buy readiness.
  Action economy is disabled for `extracted_freeciv` replay slices and allows a
  repeated deferred action if the turn does not advance, preventing offline
  proof and mock-env deadlocks. A short seed 616 post-patch diagnostic
  (`stage2_action_economy_25t`) reduced candidate selected actions to `13/36`
  env steps with `23` turn-boundary null actions, but still reached only
  3 cities. Treat action economy as improved; the remaining Stage-2 blocker is
  fourth-city production/settler timing after city 3.
  The production-timing patch removes old three-city ceilings from settlement
  territory, and cartographer advisors by carrying dynamic
  `target_city_floor`; city plans can publish `fourth_city_timing`; governor
  repair considers all active governor role tasks; and size-one settler buys
  are allowed only under a high-pressure `expansion_output_bottleneck`. Re-run
  a short single-seed Stage-2 benchmark before treating this as a live
  improvement.
  A partial `stage2_production_timing_25t` rerun confirmed this patch is active
  but exposed route quality as the next blocker: candidate founded city 3 one
  turn later after low-confidence westward settler moves. The route critic now
  breaks generic movement ties for low-confidence `settlement_executor` moves
  while below `target_city_floor`, without overriding confident settlement
  movement.
  For route-only proof, use `stage2_bc_benchmark --variant candidate` after
  clearing stale allocator reservations with
  `python -c "from civrealm.freeciv.utils.port_utils import Ports; Ports.clear()"`.
  The route critic now records `settlement_route_evaluation` and falls back to
  `fallback_momentum_no_known_site` for below-target settlers when no known map
  site is available.
  The Stage-2 benchmark also reports `post_third_settler_queue_turn`,
  `post_third_settler_buy_turn`, `queue_preservation_count`, and
  `settlement_route_repair_count`; use those fields to distinguish missing
  production surfaces from route/founding failures. A pending legal
  `build city` is only partial pipeline capacity, so advisor reports should
  keep settler production pressure active while
  `city_count + settlement_action_count < target_city_floor`.
  The Stage-2 quest proxy also keeps emergency defense above wonder pursuit
  when `need_defense=True`.
- Refresh strategist few-shot examples from promoted growth traces:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.llm.few_shot_harvest --report traces/training/bc_third_city_promotion_report.json --out traces/few_shot/strategist.jsonl --max-examples 30
- Offline queued-settler replay before any new live Stage-2 gate:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.validation.queued_settler_replay_probe --trace traces\runs\live_multiciv\stage2_focused_candidate_50t_candidate_only_v2_candidate_seed818_50t.jsonl --checkpoint ckpts\civ_team\executor_bc_agent_state.pt --checkpoint ckpts\civ_team\executor_bc_stage2_focused_candidate.pt --out traces\diagnostics\queued_settler_replay_seed818.json
  This scores saved post-third-city city-output surfaces without Docker or
  Ollama. If it passes, the issue is not "choose buy when legal"; focus on
  queue maturity, buy readiness, and route/production timing before another
  server run.
- Offline CivTeam tests should pass with Freeciv stopped:
  .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team
  Current offline result: `522 passed, 2 skipped`.
- Profile LLM runtime optimizations before changing defaults:
  .\.venv\Scripts\python.exe -m civrealm.civ_team.validation.llm_optimization_profile --execute
  This writes `traces/profiling/llm_opts_2026_05.md` for strategist cache,
  parallel subagents, structured output, and few-shot A/B decisions.

Game-theory grounding tests:
- .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_game_theory_grounding.py

Agent/env contract tests:
- .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_env_contracts.py

Ownership, fusion, and offline training architecture tests:
- .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_fusion_and_advisors.py tests\civ_team\test_trace_training_architecture.py

Role subagent and large-agent handoff tests:
- .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_role_subagents.py tests\civ_team\test_swarm_memory_bridge.py

Module-purpose and anti-bloat guard:
- .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_module_purpose.py

Multiagent ecosystem contract:
- .\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_multiagent_ecosystem.py
- Live council routing proof is covered by that test file: `CivTeam.act`
  routes a strategist replan through council, records `macro_directive`
  handoffs, and includes council context in the action trace.

Offline trace distillation smoke:
- .\.venv\Scripts\python.exe -m civrealm.civ_team.train.offline_distill --trace traces/heuristic.jsonl --epochs 2 --out ckpts/civ_team/source_role_prior.pt

## 8) Visuals You Can See

- Live game UI: http://localhost:8080
- Score plots: generated by env.plot_game_scores() under plot_game_scores/
- Game score JSON snapshots: under game_scores/
- Optional screenshots:
  enable debug.take_screenshot and debug.wait_for_observer in config

## 9) Quick Troubleshooting

- Docker not responding:
  restart Docker Desktop; re-run docker ps
- Ray unavailable:
  use Python 3.11 env; check with python -m pip show ray
- Port conflicts:
  switch --client_port to an unused port (6001-6009) and retry
