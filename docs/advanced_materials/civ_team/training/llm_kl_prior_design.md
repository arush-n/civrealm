# LLM KL-Prior Design

## Purpose

The LLM strategist produces goals and doctrine, but PPO can still learn policies that ignore that intent if scalar rewards are easier to exploit. KL-prior regularization makes the tensor executor treat LLM intent as a training prior, not a hard rule.

The mechanism is training-only. At runtime the tensor policy remains a fast legal-action scorer.

## Prior Distribution

For each policy decision, build a prior over the legal action set:

```text
p_prior(a | s, g, A) = normalized score from LLM/task-board intent
```

The first version should avoid live LLM calls inside PPO. Use cached trace fields:

| Signal | Prior effect |
|---|---|
| `tensor_task_board.expected_action_categories` | Boost matching action categories |
| `GoalVector.build_focus` | Boost matching city production actions |
| `GoalVector.tech_focus` | Boost matching tech actions |
| `opening_plan.unit_orders` | Boost settlement/road/scout unit actions |
| `diplomacy_review` | Downweight unsafe concessions/aggression |

If a trace contains an explicit LLM-preferred legal action, treat it as a sharper distribution. Otherwise keep the distribution soft so PPO can outperform the LLM.

## KL Term

Add to PPO loss:

```text
L = L_clip + c_v * L_value - c_e * H(pi)
    + kl_prior_coef(t) * KL(p_prior || pi_theta)
```

Use `KL(p_prior || pi)` so the penalty is high when the policy assigns near-zero probability to actions the LLM strongly recommends. Clamp prior probabilities with epsilon.

## Annealing

Use a high prior early and decay it:

```text
kl_prior_coef(t) = initial_coef * max(min_coef, exp(-t / decay_steps))
```

Suggested defaults:

| Parameter | Value |
|---|---:|
| `initial_coef` | 0.05 |
| `min_coef` | 0.005 |
| `decay_steps` | 50_000 policy decisions |

Stage-1/2 BC checkpoints should start with lower KL than scratch PPO, because BC already encodes teacher behavior.

## Caching Strategy

Do not query an LLM during every PPO update. Use one of these sources:

1. Existing trace fields from live/hybrid runs.
2. Offline batch annotation of legal-action sets.
3. Cached strategist outputs keyed by state signature and legal action summary.

Live LLM calls are allowed only for small diagnostics because they make training nondeterministic and slow.

## Failure Modes

| Failure | Mitigation |
|---|---|
| LLM prior is legal but strategically weak | Decay KL and require live promotion metrics |
| Prior collapses exploration | Keep entropy bonus and soft prior temperature |
| Prompt drift changes policy target | Version prior schema and cache key |
| Prior overfits expansion | Use role/category-balanced trace sampling |

## Ablation

Report at least:

| Run | Purpose |
|---|---|
| PPO baseline | Shows normal RL improvement |
| PPO + goal shaping | Tests LLM goal credit |
| PPO + KL prior | Tests LLM action-intent transfer |
| PPO + goal shaping + KL | Tests combined LLM-to-RL loop |
