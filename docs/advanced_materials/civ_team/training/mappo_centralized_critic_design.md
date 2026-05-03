# MAPPO Centralized Critic Design

## Purpose

The current tensor executors act independently while sharing a blackboard. That is valid decentralized execution, but PPO still credits each role from mostly local rollouts. The next MARL step is centralized training with decentralized execution (CTDE): role policies keep their normal env-facing interfaces, while training adds one value function that can read the joint team state.

This follows the MAPPO pattern: decentralized actors, centralized critic, shared rollout buffer, and policy updates that use team-level context only during training.

## Observation Stitching

The centralized critic should not ingest raw Freeciv tensors directly at first. It should stitch the already normalized CivTeam surfaces:

| Source | Critic features |
|---|---|
| `GoalVector` | expansion, military, tech, diplomacy weights; primary rival present; focus-list counts |
| `environment_frame` | city/unit/enemy counts, phase, affordance flags, pressure scores |
| `foreign_relations` | max threat, mean trust, hostile count, primary rival threat/trust |
| `tensor_task_board` | per-role max priority, task count, expected categories |
| `metrics` | fallback rate, tensor action counts, repair counts, role action counts |
| role-local snapshot | current role id, actor type, legal action count, focused tensor identity |

The first critic can be an MLP over scalarized features plus learned role embeddings. A graph or set encoder can replace it later, but only after the scalar critic improves promotion metrics.

## Parameter Sharing

Use one shared critic for all executor roles and keep actor heads role-specific.

| Component | Sharing decision | Reason |
|---|---|---|
| Actor trunk | Optional shared trunk for engineer/governor/military/economy after BC warm start | Similar legal-action scoring shape, but role-specific action priors still matter |
| Actor head | Per role | Prevent governor production behavior from overwriting engineer movement behavior |
| Critic trunk | Shared | Team reward and blackboard state are joint |
| Role embedding | Shared lookup | Lets the critic learn role-specific credit assignment |

Start with frozen or slowly updated actors loaded from the promoted BC checkpoint. This isolates critic bugs from policy-drift bugs.

## Update Flow

1. Collect rollouts from multiple roles in the same CivTeam episode.
2. Store each policy decision with role id, local snapshot, legal action set, log probability, reward, done, and a frozen copy of critic features.
3. Compute team-level returns and advantages using the centralized critic.
4. Update each role policy only on its own decisions.
5. Update the shared critic on all decisions.
6. Report per-role advantage mean, value loss, policy KL, repaired-action rate, fallback rate, and city-count milestones.

## Reward And Credit

Use existing minitask/live reward as the base. Add optional goal-attainment shaping behind a flag:

```text
r_goal = coef * [city_delta * expansion_weight
               + threat_reduction * military_weight
               + tech_progress * tech_weight
               + treaty_progress * diplomacy_weight]
```

The critic sees all terms; actors receive the shaped advantage. The shaping coefficient must be logged and ablated because it can teach shortcut behavior.

## Promotion Gate

Do not promote MAPPO by loss curves alone. Promote only if a 3-seed live comparison improves or matches:

| Metric | Gate |
|---|---|
| Mean city count | Not below current BC baseline |
| Third-city timing | No regression greater than 2 turns |
| Fourth-city seeds | At least 1 of 3 once Stage-2 data is active |
| Fallback rate | Not higher than current model-backed baseline |
| Illegal/repaired rate | No increase |
| Source mix | Tensor policy still owns low-level actions |

## Initial Implementation Slice

1. Add `CentralizedCriticFeatures` extractor from blackboard + role snapshot.
2. Extend rollout records with `critic_features`.
3. Add a shared value model in PPO config behind `centralized_critic=True`.
4. Keep actors unchanged.
5. Run joint engineer+governor first, then add military/economy.
