# CivTeam Validation

Validation modules produce evidence artifacts from real traces and small
environments. They should answer stronger questions than "did pytest pass?"

- Are selected actions legal?
- Did information and handoffs follow the intended architecture?
- Do tensor/LLM/source labels match the design registry?
- Can the team act on extracted Freeciv decision surfaces?
- Do small civ-vs-civ arenas produce coherent multi-role behavior?
- Does a live Docker game with CivTeam plus Freeciv AI civs expose real growth
  and interaction evidence over multiple turns?
- Can `parallel_benchmark.py` collect teacher/model traces across seeds with Ray
  while preserving the same trace schema as `live_multiciv.py`?
- Does `system_flaw_audit.py` find context, fallback, or trace-evidence flaws
  that should block architecture claims?
- Does `goal_causality_probe.py` prove that changing only the LLM GoalVector
  changes government routing and tensor task pressure on the same legal surface?
- Does `strategic_divergence_benchmark.py` show same-seed live runs diverge
  when the strategist is forced into different high-level personas?

## CI-Style Strategic Divergence Gate

Use the strategic divergence benchmark as the cheap regression gate for
"LLM intent was ignored" failures. It now checks not only that variants differ,
but also that the default expansion and military personas hit their expected
government agenda, doctrine, and focused tensor task agents. Runs at turn 20 or
later also fail if the expansion persona finishes below
`--min-expansion-city-count` cities, default `2`.

Example GPU-backed local gate:

```powershell
$env:CIVTEAM_OLLAMA_MODEL='qwen3.5:0.8b'
$env:CIVTEAM_OLLAMA_SWARM_MODEL='qwen3.5:0.8b'
$env:CIVTEAM_OLLAMA_NUM_GPU='999'
$env:CIVTEAM_OLLAMA_MAIN_GPU='0'
python -m civrealm.civ_team.validation.strategic_divergence_benchmark `
  --mode government_hybrid `
  --seed 414 `
  --max-turns 20 `
  --max-steps 240 `
  --civs 4 `
  --min-expansion-city-count 2 `
  --prefix strategic_divergence_ci `
  --out traces/diagnostics/strategic_divergence_ci.json
```

Fail the gate if `ok` is false or if findings include agenda/doctrine collapse,
missing expected tensor task agents, identical role distributions, or
`expansion_city_count_below_min`.

Use a stricter third-city gate when evaluating promoted expansion policies:

```powershell
python -m civrealm.civ_team.validation.strategic_divergence_benchmark `
  --existing-report traces/runs/live_multiciv/strategic_divergence_ci_expansion_seed414_20t.json `
  --existing-report traces/runs/live_multiciv/strategic_divergence_ci_military_seed414_20t.json `
  --max-turns 20 `
  --max-steps 240 `
  --min-expansion-city-count 3 `
  --out traces/diagnostics/strategic_divergence_ci_third_city_rescore.json
```

The `--existing-report` path re-scores completed live reports without re-running
Freeciv, which makes validation-threshold changes auditable against immutable
trace evidence.

## Parallel Trace Collection

`parallel_benchmark.py` runs the existing `live_multiciv` episode runner across
multiple seeds and modes with Ray. It is a wrapper around the sequential runner,
so action traces, public-thought logs, source-governance metrics, and growth
reports keep the same schema as normal live validation.

Example teacher collection:

```powershell
python -m civrealm.civ_team.validation.parallel_benchmark `
  --mode heuristic `
  --seed 101 --seed 202 --seed 303 `
  --max-steps 50 `
  --parallelism 3 `
  --prefix teacher_batch
```

Example model comparison:

```powershell
python -m civrealm.civ_team.validation.parallel_benchmark `
  --mode heuristic `
  --mode bc_executor `
  --mode government_hybrid `
  --seed 101 --seed 202 --seed 303 `
  --max-steps 50 `
  --parallelism 2 `
  --prefix promoted_benchmark
```

Model-backed modes default to model-only source governance, so heuristic
fallback cannot hide failures. Use `--allow-heuristic-fallback` only for
bootstrap data collection.
