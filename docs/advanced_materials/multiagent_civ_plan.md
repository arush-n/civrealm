# Multiagent Civilization Plan (RL + LLM)

This document proposes a multiagent architecture where each civilization is controlled by a team of specialized agents (multiple policies), instead of one monolithic policy.

## Goal

Build a hierarchical, cooperative multiagent system per civilization:

- Strategic LLM agents for high-level planning and diplomacy.
- Tactical RL agents for city, military, economy, and technology execution.
- A coordinator that allocates subgoals and resolves conflicts.

## Visual 1: Per-Civilization Multiagent Architecture

```mermaid
flowchart LR
  O[Observation Stream] --> C[Coordinator]
  C --> S[Strategist LLM]
  C --> D[Diplomacy LLM]
  C --> E[Economy RL]
  C --> M[Military RL]
  C --> T[Tech RL]
  C --> Y[City RL]

  S --> G[Subgoals]
  D --> G
  G --> C

  E --> A[Action Proposals]
  M --> A
  T --> A
  Y --> A

  A --> R[Action Arbiter]
  R --> P[Final Env Action]
  P --> O
```

## Visual 2: Training and Inference Loops

```mermaid
sequenceDiagram
  participant Env as CivRealm Env
  participant Coord as Coordinator
  participant LLM as LLM Agents
  participant RL as RL Agent Set
  participant Buffer as Replay/Trajectory Buffer

  Env->>Coord: observations, info
  Coord->>LLM: strategic context
  Coord->>RL: tactical state slices
  LLM-->>Coord: goals, constraints
  RL-->>Coord: candidate actions + values
  Coord->>Env: selected action
  Env-->>Buffer: transitions, rewards, tags
  Buffer-->>RL: minibatches (training)
  Buffer-->>LLM: distilled traces (optional)
```

## Proposed Agent Split Per Civilization

1. Strategist LLM
- Handles long-horizon goals, victory path shifts, risk posture.

2. Diplomacy LLM
- Handles treaties, threats, negotiations, alliance strategy.

3. Military RL
- Unit movement, attack priorities, defense posture.

4. Economy RL
- Budget allocation, production policy, growth optimization.

5. City RL
- City tile work/unwork, build queue specialization.

6. Tech RL
- Research policy and tactical tech switching.

7. Coordinator + Arbiter
- Merges intents, enforces legal/priority constraints, outputs final action.

## Reward Design (Multiagent)

Use a hybrid reward vector:

- Shared civ-level reward: victory progress, survival, score delta.
- Role-local reward: role-specific KPIs (economy growth, battle efficiency, etc.).
- Coordination bonus: agreement quality and low-conflict arbitration.

Example weighted objective:

R_total = w_shared * R_shared + sum_i (w_i * R_role_i) + w_coord * R_coord

## Communication Protocol

- Coordinator publishes a compact state summary each turn.
- Role agents return:
  - intent type
  - confidence
  - utility estimate
  - fallback action (if blocked)
- Arbiter resolves with rule priority + learned tie-break model.

## Roadmap (Phased)

Phase 1: Static decomposition
- Hard-split action space by actor type (city/unit/tech/dipl/gov).
- Train separate RL heads or separate policies.

Phase 2: Coordinator introduction
- Add centralized coordinator with deterministic arbitration.
- Add logging of conflicts and overridden proposals.

Phase 3: LLM strategic layer
- Add Strategist and Diplomacy LLM for goal shaping only.
- Keep tactical actions RL-only at first.

Phase 4: Learned arbitration
- Train arbiter on offline traces from strong runs.
- Introduce confidence-aware blending.

Phase 5: Population-based training
- Train civ-agent teams with diverse personalities/strategies.
- Self-play league among multiagent teams.

## Concrete Repo Changes To Start

1. New package: src/civrealm/agents/multiagent/
- coordinator.py
- arbiter.py
- role_agents/ (military.py, economy.py, city.py, tech.py, diplomacy.py)

2. New runner
- src/civrealm/runners/multiagent_runner.py

3. New config files
- src/civrealm/configs/multiagent_settings.yaml
- role-specific hyperparameter files

4. New logging schema
- Per-role action proposal logs
- Coordinator conflict/override logs
- Team-level metrics dashboard

5. Evaluation additions
- Team coordination score
- Role contribution ablations
- Robustness under adversarial diplomacy

## Visual 3: Proposed Metrics Dashboard

```mermaid
flowchart TB
  A[Win Rate] --> Z[Team Scorecard]
  B[Score Delta] --> Z
  C[Coordination Conflicts] --> Z
  D[Diplomatic Outcomes] --> Z
  E[Role-specific KPI] --> Z
  F[Sample Efficiency] --> Z
```

## Minimal First Experiment

- Keep existing environment and action APIs unchanged.
- Implement only 2 tactical RL roles first:
  - City RL
  - Unit RL
- Add lightweight coordinator to alternate role control by turn phase.
- Compare against baseline Random/Controller agents.

Success criteria:
- Better score delta than single baseline policy.
- Fewer invalid/low-value actions.
- Stable training across seeds.
