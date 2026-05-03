# LLM Tuning Over Time For CivTeam

## Thesis

Treat the LLM layer as the civilization brain and the tensor layer as grounded
execution. The brain should improve from controlled workflow outcomes before we
spend compute on weight updates.

The lowest-compute loop is:

1. Run controlled workflow scenarios.
2. Convert outcomes into reflection memory and preference pairs.
3. Feed reflection memory back into prompts.
4. When enough data exists, tune a small strategist/science/diplomacy model
   with preference learning or LoRA.
5. Re-evaluate with no-fallback workflow audits.

## Research Anchors

- [ReAct](https://arxiv.org/abs/2210.03629): language agents should
  interleave reasoning and environment actions, which matches our
  observe-think-act trace loop.
- [SayCan](https://arxiv.org/abs/2204.01691): high-level language intent
  should be combined with grounded affordances, which matches the LLM goal plus
  tensor legal-action interface.
- [Reflexion](https://arxiv.org/abs/2303.11366): agents can improve through
  verbal feedback memories without immediate weight updates, which matches
  `reflection_memory` JSONL.
- [Voyager](https://arxiv.org/abs/2305.16291): embodied agents can accumulate
  skills and self-verification from environment feedback, which matches
  controlled workflow reports.
- [Self-Refine](https://arxiv.org/abs/2303.17651): models can improve outputs
  by iterative feedback and revision, which suggests using failed workflow
  reports as critique prompts.
- [DPO](https://arxiv.org/abs/2305.18290): preference pairs can tune models
  directly without a separate reward model, which matches winner/loser workflow
  pairs.
- [Constitutional AI / RLAIF](https://arxiv.org/abs/2212.08073): AI feedback
  can produce preference data when human labels are scarce, which fits
  low-compute scenario scoring.
- [AgentTuning](https://arxiv.org/abs/2310.12823): heterogeneous agent
  trajectories can improve general agent ability, which fits our traces from
  strategist, science, diplomat, and arena workflows.

## Practical Pipeline

Run controlled workflows:

```powershell
python -m civrealm.civ_team.validation.workflow_scenarios `
  --spec proof_of_concepts/controlled_workflows/workflow_specs.json `
  --out traces/runs/workflows/controlled_workflow_report.json
```

Build tuning artifacts:

```powershell
python -m civrealm.civ_team.train.llm_feedback `
  --workflow-report traces/runs/workflows/controlled_workflow_report.json `
  --out traces/training/llm_feedback_dataset.json `
  --reflection-jsonl traces/training/llm_reflection_memory.jsonl `
  --preference-jsonl traces/training/llm_preference_pairs.jsonl
```

Use `traces/training/llm_reflection_memory.jsonl` first as prompt memory. Use
`traces/training/llm_preference_pairs.jsonl` later for DPO/LoRA when we have enough diverse
workflow results.

Run repeated workflow learning probes:

```powershell
python -m civrealm.civ_team.validation.workflow_learning `
  --scenario-id border_war `
  --opponent-style military `
  --episodes 12 `
  --turns 12 `
  --out traces/runs/workflows/workflow_learning_over_time_long.json `
  --reflection-out traces/runs/workflows/workflow_learning_reflection_memory_long.jsonl
```

This is a low-compute proxy for LLM improvement. The strategist chooses a
high-level doctrine, receives sim details after the episode, stores score
delta, relations, final civ state, event counts, and role coverage, then
chooses again. The validation checks that decisions change over time and that
the post-memory doctrine matches the best observed doctrine for the scenario.
Each decision also writes a compact reasoning memory with the prior memories it
read, score ranking, state facts, and a short rationale.

For prompt-memory experiments, combine base workflow reflections and over-time
learning reflections:

```powershell
Get-Content traces\training\llm_reflection_memory.jsonl, `
  traces\runs\workflows\workflow_learning_reflection_memory_long.jsonl `
  | Set-Content -Encoding utf8 traces\training\llm_reflection_memory_over_time_long.jsonl
```

If you want Ollama reasoning traces back during low-VRAM model tests, opt in
explicitly:

```powershell
$env:CIVTEAM_OLLAMA_TEST_THINK = "true"
```

Keep it off for fast smoke tests; turn it on for diagnosis runs where extra
latency is acceptable.

## Guardrails

- Do not tune on exact action strings alone; tune on state, doctrine, legal
  affordances, and outcome.
- Do not count heuristic fallback as success in LLM-owned modes.
- Keep small-model tests under the low-VRAM profile before trying larger models.
- Re-run controlled workflows after any prompt, adapter, or training change.
