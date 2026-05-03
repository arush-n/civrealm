# CivTeam Mechanistic Validation Framework

This document defines the proof standard for CivTeam beyond "tests pass."
Passing unit tests means the code path runs. Mechanistic validation asks whether
the system behaves like a hierarchical civilization controller:

```text
LLM/advisor brains -> explicit civilization command -> tensor/heuristic hands
                   -> legal Freeciv action -> observed game transition
```

## Theory Model

We treat CivTeam as a hierarchical partially observed decision process with a
principal-agent split.

```text
s_t = (obs_t, info_t, blackboard_t)
c_t = B_phi(s_t)                         # brain command
a_t ~ pi_theta^role(. | s_t, c_t, A_t)   # executor action
A_t = legal Freeciv affordances
```

The brain is not allowed to move pieces directly except for high-level
language-native domains such as diplomacy and science. It sets command state:

```text
c_t = (goal_weights, stances, tech_focus, build_focus, fronts, flags)
```

The executor policy is the "hands and wheels":

```text
pi_theta(a | s_t, c_t, A_t)
  = softmax(f_theta(E_state(s_t), E_command(c_t), E_action(a)))
```

The arbiter is a principal-agent contract enforcer. It can accept proposals only
when these conditions are true:

```text
a in A_t
owner(role, ctrl_type(a)) = true
source in {llm, tensor_policy, heuristic, utility}
trace.action_tuple = env.step(action_tuple)
```

## Why This Is Not Just Unit Testing

The audit checks falsifiable properties that can fail even when unit tests pass.

| Metric | What It Tries To Falsify |
|---|---|
| `legality_rate` | Agents invent actions not exposed by Freeciv. |
| `trace_match_rate` | The trace says one thing while `env.step` receives another. |
| `ownership_rate` | Roles overwrite each other or act outside their domain. |
| `tensor_coupling_rate` | Tensor actions ignore the LLM/advisor command channel. |
| `required_category_coverage` | The team behaves like isolated moves, not a civilization. |
| `counterfactual_command_sensitivity` | The command channel is decorative rather than behavior-shaping. |

## Civilization Coverage

A short smoke should cover at least a useful subset of:

```text
settlement, infrastructure, exploration, city_growth,
research, economy_policy, diplomacy, defense
```

Not every trace needs every category. But if a long trace has only movement and
city production, then the agents are not managing a civilization; they are only
pressing legal buttons.

## Counterfactual Command Sensitivity

For each recorded executor action category, we score how compatible it is with
four pure commands:

```text
c_expansion = (0.85 expansion, 0.05 military, 0.05 tech, 0.05 diplomacy)
c_military  = (0.05 expansion, 0.85 military, 0.05 tech, 0.05 diplomacy)
c_tech      = (0.05 expansion, 0.05 military, 0.85 tech, 0.05 diplomacy)
c_dipl      = (0.05 expansion, 0.05 military, 0.05 tech, 0.85 diplomacy)
```

If all categories score identically under all commands, the hierarchy is fake:
the brain command contains information, but the executor interface does not
make that information operational.

## Practical Audit Command

```powershell
python -m civrealm.civ_team.train.interaction_audit `
  --trace traces\runs\proofs\long_hybrid_civ_behavior_fixed_12t.jsonl
```

Expected proof surface:

```text
ok = true
legality_rate = 1.0
trace_match_rate = 1.0
ownership_rate >= 0.95
tensor_coupling_rate >= 0.80
required_category_coverage >= 0.55
goal_source.llm >= 1
```

## Design Anchors

The architecture borrows from:

- Options / hierarchical RL: high-level decisions select temporally meaningful
  sub-behaviors rather than flat primitive actions.
- Feudal RL: managers emit goals, workers execute grounded actions.
- SayCan: language intent is only useful when combined with action affordances.
- Dec-POMDP / multi-agent control: each role has partial information and a
  bounded action domain.
- Principal-agent framing: the strategist sets incentives/commands; executors
  must remain aligned and auditable.

## Failure Interpretation

An audit failure is not automatically a bug in one module. It points to which
claim was falsified:

```text
illegal action        -> env/action-name boundary issue
ownership violation   -> role contract or arbiter issue
low tensor coupling   -> command/advisor state not reaching policies
low category coverage -> not civilization-like enough for that trace
low sensitivity       -> brain command may be decorative
```

This is the standard we should use before training: the hierarchy must be
grounded, coupled, and falsifiable before PPO or imitation learning can be
trusted.
