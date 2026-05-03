# CivTeam Training

Training code is organized around the hierarchy:

```text
LLM brain command -> tensor/heuristic executor action -> env feedback
```

- `hierarchy.py`: trace features connecting commands to actions.
- `hierarchical_distill.py`: offline executor prior training.
- `behavior_clone_executor.py`: warm-start tensor executors from heuristic or
  stronger teacher traces, with settlement/action-category weighting.
- `stage2_trace_filter.py`: filters live reports that reached the fourth-city
  or first-wonder frontier into tagged `stage=2` BC rows for weighted
  continuation training.
- `stage2_settler_latency.py`: analyzes Stage-2 source reports for city-3
  founding, Settlers queue, inferred settler completion, fourth-city founding,
  and size/food at queue time before changing BC/PPO targets.
- `delegation.py`: extracts agent-local `delegate` vs `process_self` examples
  from traces and trains the low-compute linear routing policy from the same
  schema.
- `arena_executor.py`: low-compute tabular role training in extracted arenas.
  It evaluates learned roles inside a full scripted civilization before any
  live Freeciv test is justified.
- `arena_preference_prior.py`: training-only bridge from reward-positive arena
  policies to soft Freeciv action relabeling priors. It is not a runtime
  controller.
- `ppo.py`: goal-conditioned PPO.
- `ctde.py`: MAPPO-style centralized critic that can train on joint
  blackboard/team features while each role policy still executes independently.
- `joint_training.py`: multi-role PPO coordinator with decentralized role
  policies, one shared CTDE critic, and one shared optimizer.
- `joint_rollout.py`: shared-env CTDE collector that splits selected
  tensor-policy samples by role while leaving unselected proposals out of actor
  PPO updates.
- `joint_gate.py`: promotion-style health gate for CTDE live probe reports.
- `joint_live_probe.py`: bounded Freeciv minitask probe comparing shared-env
  CTDE collection against equivalent single-role PPO collection.
- `joint_tiny_train.py`: one-update CTDE trainer that saves checkpoints only
  when collection and post-update gates both pass.
- `goal_reward.py`: optional goal-attainment shaping that credits tensor
  policies for satisfying the current LLM/council `GoalVector`; keep
  `--goal-shaping-coef 0.0` for ablations and raise it only in paired runs.
- `promotion.py`: checkpoint promotion gate that combines BC metrics with live
  smoke/fallback trace audits before defaults are replaced. Runtime promotion
  requires at least three live candidate traces by default, and supplied growth
  reports must show improvement rather than only no regression. Expansion
  promotions should also pass `--min-city-growth-actions 1` so a checkpoint
  cannot improve unit movement while starving governor/city-growth execution.
- `interaction_audit.py`: mechanistic trace checks.
- `jax_replay.py`: optional fast replay utilities when available.
- `imitation/`: teacher-trace warm starts for tensor executors.
- `reinforcement/`: reward-learning namespace for PPO/self-play policy
  improvement.
- `replay/`: offline trace featurization and diagnostics.

Training should consume architecture traces rather than bypassing them.

Current canonical teacher set:

- `traces/training/teacher/teacher_heuristic_4civ_100step_antibacktrack_actions.jsonl`
- `traces/training/teacher/teacher_heuristic_4civ_100step_antibacktrack_b_actions.jsonl`
- `traces/training/teacher/teacher_heuristic_4civ_100step_antibacktrack_c_actions.jsonl`

Those traces are the default low-level executor teacher until a stronger,
documented dataset replaces them.

Baseline alignment:

- CivRealm tensor baseline trains over restricted legal tensor action spaces and
  uses PPO for policy/value improvement.
- CivRealm LLM baseline keeps language reasoning at the planning/advisor layer.
- CivTeam combines those: LLM/council commands condition tensor legal-action
  rankers, then traces prove source attribution and env tuple legality.

Advanced MARL hooks:

- CTDE is opt-in by passing `CentralizedTeamCritic` into `PPOTrainer`; this
  changes the value baseline, not the env-facing action API.
- Multi-role CTDE is opt-in through `JointRoleTrainer`. This is the preferred
  next stage before recurrence because it exposes cross-role failures such as
  governor/economy starving military pressure.
- Learned role communication is opt-in via `GoalConditionedPolicy(comm_dim=N)`.
  Policies publish bounded message vectors to the blackboard and read aggregated
  peer messages on later decisions.
- LLM-as-prior regularization is opt-in through `PPOConfig.prior_kl_coef`; a
  rollout snapshot must provide `prior_probs` or `action_prior` over the same
  legal-action list.

Recommended PPO ablation:

```powershell
python -m civrealm.civ_team.train.curriculum_runner `
  --role governor `
  --goal-shaping-coef 0.0 `
  --rollouts-per-update 1

python -m civrealm.civ_team.train.curriculum_runner `
  --role governor `
  --goal-shaping-coef 0.1 `
  --rollouts-per-update 4
```

Promote only if the shaped run improves live goal-action alignment without
regressing fallback rate, survival, city count, or source distribution.

Recommended third-city BC promotion guard:

```powershell
python -m civrealm.civ_team.train.promotion `
  --training-report traces/training/bc/bc_third_city_candidate_report.json `
  --candidate-ckpt ckpts/civ_team/executor_bc_third_city_candidate.pt `
  --target-ckpt ckpts/civ_team/executor_bc_agent_state.pt `
  --trace traces/runs/live_multiciv/candidate_seed616_20t_actions.jsonl `
  --trace traces/runs/live_multiciv/candidate_seed717_20t_actions.jsonl `
  --trace traces/runs/live_multiciv/candidate_seed818_20t_actions.jsonl `
  --candidate-growth-report traces/runs/live_multiciv/candidate_seed616_20t.json `
  --candidate-growth-report traces/runs/live_multiciv/candidate_seed717_20t.json `
  --candidate-growth-report traces/runs/live_multiciv/candidate_seed818_20t.json `
  --baseline-growth-report traces/training/teacher/live_third_city/teacher_seed616_20t.json `
  --baseline-growth-report traces/training/teacher/live_third_city/teacher_seed717_20t.json `
  --baseline-growth-report traces/training/teacher/live_third_city/teacher_seed818_20t.json `
  --trace-mode government_hybrid `
  --min-live-traces 3 `
  --min-city-growth-actions 1
```

Recommended Stage-2 fourth-city / wonder continuation:

```powershell
python -m civrealm.civ_team.train.stage2_trace_filter `
  --glob "traces/runs/live_multiciv/*.json" `
  --out traces/training/stage2_dataset.jsonl

python -m civrealm.civ_team.train.behavior_clone_executor `
  --trace traces/training/teacher/expansion_timing_teacher.jsonl `
  --trace traces/training/teacher/governor_city_timing_teacher.jsonl `
  --trace traces/training/stage2_dataset.jsonl `
  --teacher-source expansion_timing_teacher `
  --teacher-source stage2_expansion_timing_teacher `
  --teacher-source stage2_city_timing_teacher `
  --teacher-source tensor_policy `
  --init-checkpoint ckpts/civ_team/executor_bc_agent_state.pt `
  --feature-variant route_v7 `
  --objective-id fourth_city_first_wonder `
  --category-balance-target 600 `
  --validation-fraction 0.15 `
  --stage-weight 3.0 `
  --out ckpts/civ_team/executor_bc_stage2_candidate.pt `
  --report-out traces/training/bc/bc_stage2_candidate_report.json
```

Evaluate Stage-2 with promotion objective `fourth_city_first_wonder`. The
default gate requires at least one fourth-city seed, preserves the third-city
gate, and treats first-wonder evidence as a warning unless explicitly promoted
with a strict wonder requirement.

Before changing the Stage-2 objective or retraining for fourth-city timing,
diagnose the actual bottleneck:

```powershell
python -m civrealm.civ_team.train.stage2_settler_latency `
  --dataset traces/training/stage2_dataset.jsonl `
  --out traces/diagnostics/stage2_settler_latency.json
```

Use `queue_to_complete_turns > 12` as evidence for production/food latency.
If queue-to-complete is normal but completion-to-fourth-city is high, prioritize
settler route/founding fixes instead.
