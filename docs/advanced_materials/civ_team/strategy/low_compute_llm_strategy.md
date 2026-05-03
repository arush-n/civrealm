# CivTeam Low-Compute LLM Strategy

This note defines how CivTeam should keep strategic intelligence high while
running on lower-powered local models. The goal is not to make every role
"more agentic"; it is to spend language-model calls only where language adds
decision value beyond the tensor policies and heuristics.

## Design Principle

Treat LLM inference as a scarce resource:

```text
cost_t = sum_r I[LLM role r called at turn t] * latency(r, model_r)
subject to cost_t <= B_turn
```

The per-step game loop should remain tensor/heuristic-first. LLMs should shape
goals, resolve rare semantic choices, and review close calls. They should not
own the hot path for movement, city production churn, or repeated legal-action
lists that already have good local affordance signals.

## Research Anchors

- [FrugalGPT](https://arxiv.org/abs/2305.05176): use prompt adaptation,
  approximation, and cascades to reduce LLM cost while preserving quality.
- [RouteLLM](https://arxiv.org/abs/2406.18665): route each query between
  weaker and stronger models instead of defaulting to the strongest model.
- [LLMLingua](https://arxiv.org/abs/2310.05736): compress prompts with a
  budget controller so the model sees the highest-signal context.
- [Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html):
  use cheaper approximation models to accelerate stronger-model decoding when
  the serving stack supports it.
- [SayCan](https://arxiv.org/abs/2204.01691): combine language intent with
  grounded affordance rather than trusting language alone.

## Runtime Allocation

| Role | Default Model | Call Pattern | Skip Rule | Fallback |
|---|---|---|---|---|
| Strategist swarm | `qwen3.5:0.8b` via `CIVTEAM_OLLAMA_SWARM_MODEL` | Async every `strategist_replan_every` turns | Keep recent events/tool context capped | Heuristic GoalVector |
| Diplomat swarm | `qwen3.5:0.8b` via `CIVTEAM_OLLAMA_SWARM_MODEL` | Event-driven only | Skip if legal list is too large | Safe diplomacy heuristic |
| Science swarm | `qwen3.5:0.8b` via `CIVTEAM_OLLAMA_SWARM_MODEL` | Only when tech choices appear | Skip if legal list is too large | `tech_focus`, then first legal |
| Critic | `qwen3.5:0.8b` | Only on tight arbiter gaps | Skip if too many proposals | No adjustment |
| Tensor roles | none | Every eligible action | N/A | Role heuristics |

The code surface for this is `src/civrealm/civ_team/llm/budget.py`.

Key defaults:

```python
LLMBudgetConfig(
    max_calls_per_turn=1,
    max_calls_per_role_per_turn=1,
    max_legal_actions_for_llm=24,
    max_recent_events=6,
    tiny_model="qwen3.5:0.8b",
    swarm_model="qwen3.5:0.8b",
    small_model="qwen3.5:2b",
)
```

## Routing Model

The ideal router chooses the cheapest model that is likely to satisfy the
contract:

```text
m*(x) = argmin_m cost(m)
subject to P(valid_json and legal_action | x, m) >= tau_r
```

For now, CivTeam uses a rule router:

```text
if swarm_agent(role):
  use CIVTEAM_OLLAMA_SWARM_MODEL, default qwen3.5:0.8b
elif role in {diplomat, science} and |A_legal| <= 8:
  use tiny model hint
elif urgency is extreme:
  allow larger model hint
else:
  use small model hint
```

This mirrors FrugalGPT/RouteLLM without adding a learned router before we have
trace labels. Once trace files contain enough `source`, `valid`, `fallback`,
latency, and reward-after-action labels, this router can become a supervised
classifier.

## Prompt And Action Pruning

The LLM should not see an unbounded action list. Each role should first form a
small candidate set:

```text
A_pruned^r = top_k(A_legal^r, heuristic_affordance),  k <= 24
```

Then the LLM may choose only from `A_pruned^r`. If the role cannot produce a
compact legal set, the adapter skips the call and the role fallback handles it.
This is cheaper and safer than asking a small model to parse a large action
menu.

## Cache And Memory

Use cache before budget spend:

```text
cached_decision = LRU(state_signature(s_t), role_context)
if cached_decision is valid:
  return cached_decision
```

Current implementation:

- Strategist calls can be wrapped by `AsyncStrategist`, which caches compact
  state signatures.
- Diplomat and science calls use tuple-key `LRUCache` entries.
- Cache hits increment `llm.cache_hit.<role>` and avoid client calls.
- Recent-event prompts are capped by `LLMBudgetConfig.max_recent_events`.

## Tensor/LLM Division Of Labor

Use this split for scale:

```text
LLM:    pick goals, stance, rare semantic decisions, close-call review
Tensor: score frequent env actions conditioned on goals
Arbiter: combine source, score, urgency, role bias, and critic delta
```

Future fusion:

```text
a* = argmax_a [
  alpha * log q_llm(a | s, g, A)
  + beta * log pi_tensor(a | s, g, A)
  + gamma * safety(a)
  - lambda * llm_cost(a)
]
```

The `- lambda * llm_cost(a)` term keeps language reasoning from dominating the
system just because it is more expressive.

## Distillation Loop

The cheap scaling path is not "bigger local model everywhere." It is:

1. Run small LLMs only where they add signal.
2. Trace every LLM action, fallback, and final env tuple.
3. Label whether the action remained legal and improved short-horizon outcome.
4. Train tensor policies and a learned arbiter on those traces.
5. Reduce LLM frequency as the tensor policies absorb stable behavior.

In effect:

```text
LLM traces -> supervised warm start -> PPO/self-play -> fewer LLM calls
```

## Acceptance Checks

Low-compute tests should stay Docker/Ollama-free:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_llm_budget.py
```

Expected proof points:

- Budget cooldowns block repeated calls.
- Huge legal sets are skipped before network calls.
- Cache hits do not spend budget.
- Budget skips fall back without incrementing `fallback.invalid_llm`.
- Routing hints prefer `qwen3.5:0.8b` for narrow diplomat/science choices and
  `qwen3.5:2b` for strategist-level reasoning.

## Next Implementation Steps

- Add latency timing to each Ollama call and write it into trace summaries.
- Add action-pruning helpers per role so legal sets are reduced before LLM
  prompting instead of only skipped.
- Train a simple router on trace rows: `role`, `turn`, `legal_count`,
  `proposal_count`, `goal`, `fallback`, `latency`, and `reward_delta`.
- Use the router to choose between no-call, `qwen3.5:0.8b`, `qwen3.5:2b`, and
  a larger model only for rare high-uncertainty decisions.
