# CivTeam Game-Theoretic Configuration Blueprint

This note configures CivTeam as a scalable multi-agent system for Freeciv:
tensor agents handle grounded action selection, LLM agents handle strategic
abstraction, beliefs, diplomacy, and critique, and the arbiter converts many
role proposals into one legal environment action.

## Research Anchors

Game-theoretic and MARL anchors:

- [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z): use a league
  of diverse policies, exploiters, and counter-strategies instead of training
  one brittle agent.
- [OpenAI Five](https://openai.com/index/dota-2-with-large-scale-deep-reinforcement-learning/):
  scale through self-play, recurrent state, action masking, and team-level
  reward.
- [PSRO / empirical game-theoretic MARL](https://arxiv.org/abs/1711.00832):
  train approximate best responses to a population mixture and select policies
  with a meta-strategy.
- [MAPPO](https://arxiv.org/abs/2103.01955): PPO can be a strong cooperative
  MARL baseline when implementation details are controlled.
- [QMIX](https://arxiv.org/abs/1803.11485): centralized training can learn a
  global team value while preserving decentralized execution.
- [MADDPG](https://papers.neurips.cc/paper/7217-multi-agent-actor-critic-for-mixed-cooperative-competitive-environments):
  centralized critics help when other agents make the environment
  non-stationary.
- [CFR / imperfect-information games](https://papers.nips.cc/paper/3306-regret-minimization-in-games-with-incomplete-information):
  regret and exploitability are the right diagnostics when beliefs and hidden
  information matter.
- [Game-Theoretic Multiagent Reinforcement Learning](https://arxiv.org/abs/2011.00583):
  frame Freeciv as a partially observable stochastic game with policies,
  beliefs, values, and equilibrium-style diagnostics.
- [Opponent Modeling in Deep Reinforcement Learning](https://arxiv.org/abs/1609.05559):
  model adaptive rivals from local observations instead of treating the
  environment as stationary.
- [Repeated Games: Cooperation and Rationality](https://cowles.yale.edu/node/145625):
  use reciprocity, self-enforcing agreements, and monitoring to reason about
  long-horizon diplomacy.
- [Negotiation and honesty in AI Diplomacy](https://www.nature.com/articles/s41467-022-34473-5):
  non-binding agreements create incentives for deviation; trust, reputation,
  and sanctioning are needed for stable cooperation.

LLM-to-policy anchors:

- [SayCan](https://arxiv.org/abs/2204.01691): combine language intent with
  grounded affordance/value, rather than trusting language alone.
- [CICERO](https://www.mit.edu/~gfarina/2022/cicero/): combine language,
  planning, belief inference, and RL for strategic negotiation.
- [LLaRP](https://arxiv.org/abs/2310.17722): language-conditioned policies can
  be trained through environment interaction.
- [Hanabi Challenge](https://arxiv.org/abs/1902.00506): hidden information,
  conventions, and partner modeling are central multi-agent problems.
- [OpenSpiel](https://arxiv.org/abs/1908.09453): use game-theoretic language,
  populations, policies, values, regrets, and exploitability as first-class
  evaluation concepts.

## Formal Model

Treat Freeciv as a partially observable stochastic game:

```text
G = (N, S, {A_i}, P, {O_i}, R, gamma)
```

- `N`: roles and external civilizations.
- `S`: latent full game state.
- `O_i`: role-local observation through `RoleContext`.
- `A_i`: legal role actions after controller/action masking.
- `P`: Freeciv transition dynamics.
- `R`: team reward plus role-shaped minigame reward.

At step `t`:

```text
s_t = (obs_t, info_t, blackboard_t)
g_t = LLMStrategist(s_t)
B_t = opponent / ally belief state
C_t = active commitments and plans
A_t = legal env actions
```

Current implementation note:

- `B_t` is now represented by `TeamBlackboard.foreign_relations`.
- It is refreshed from visible `others_player`, `others_unit`, and
  `others_city` before roles propose.
- It records threat, trust, stance, strategy, and evidence per civilization.
- Diplomat choices are legal-action checked and then game-theory checked, so a
  legal but ungrounded LLM concession can be rejected before reaching the
  arbiter.

Tensor role policy:

```text
pi_theta^r(a | s_t, g_t, B_t, C_t, A_t^r)
  = softmax(f_theta^r(E_state, E_goal, E_belief, E_commitment, E_action(a)))
```

LLM role proposal:

```text
q_phi^r(a | text(s_t), g_t, B_t, C_t, A_t^r)
  = 1 if the LLM returns exact legal action a, else 0
```

SayCan-style future fusion:

```text
score(a) =
  alpha * log q_phi(a | context)
  + beta * log pi_theta(a | tensors)
  + gamma * V_team(s_t, a)
  + delta * safety(a)
```

Current safe default:

```text
LLM -> GoalVector / belief / critique
Tensor -> role-local legal action score
Arbiter -> one final env tuple
```

## Recommended Runtime Configuration

Use a three-speed hierarchy.

Slow LLM layer:

- Strategist replans every 5 turns by default, not every action.
- Diplomat and Science call the LLM only when their controller has legal
  actions.
- Critic runs only on tight arbiter margins.
- LLM outputs must be typed: `GoalVector`, legal action string, critique delta,
  belief update, or commitment.

Fast tensor layer:

- Military, Engineer, and Governor remain tensor-first.
- Use legal action masks at every call.
- Use `GoalConditionedPolicy` as the main trainable role policy.
- Keep deterministic smoke mode separate from stochastic training mode.

Arbiter layer:

- For now: heuristic priority plus source/score/urgency metadata.
- Next: learned arbiter with centralized features.
- Later: population-aware arbiter that selects from role-policy families using
  a PSRO-style meta-strategy.

Memory layer:

- `TeamBlackboard` remains the shared state bus.
- Add only compact, typed facts:
  `beliefs`, `commitments`, `reserved_actors`, `fronts`, `city_plans`.
- Do not store long raw LLM transcripts in the game loop; summarize them.

## Training Configuration

Default near-term setup:

```text
Execution: decentralized per-role policies
Training: centralized traces and value targets
Algorithm: PPO now, MAPPO-style centralized critic next
Population: one policy per role now, policy league later
```

Stage 1: role curriculum

- Train per-role policies on minitasks and POC minigames.
- Keep other roles heuristic.
- Validate legal action source and fallback traces.

Stage 2: centralized critic

- Add a global value head over `RoleContext + GoalVector + proposal set`.
- Preserve decentralized actor heads.
- Use MAPPO-style clipping and advantage normalization.

Stage 3: league / PSRO

- Keep a small population per role:
  `current`, `best_response`, `exploiter`, `historical_best`.
- Evaluate matchups and failure modes.
- Select policy mixtures by role and scenario.

Stage 4: opponent modeling

- Track opponent unit pressure, expansion, diplomacy stance, threat level, and
  trust.
- Feed compact beliefs into LLM prompts and tensor encoders.
- Use regret/exploitability-style metrics to detect predictable strategies.

## Role Configuration

Strategist

- Owns `GoalVector`, high-level plans, and scenario priorities.
- Should not emit env actions.
- Produces low-frequency strategic pressure, not per-step micromanagement.

Diplomat

- Owns treaty and stance decisions.
- Maintains belief about rivals and commitments.
- Should be LLM-first only when diplomacy actions exist; otherwise idle.
- Uses repeated-game reciprocity: cooperate with trustworthy partners,
  de-escalate/deter hostile rivals, and reject unilateral concessions when
  threat is high and trust is low.

Science

- LLM can rank tech choices using strategic context.
- Tensor policy should later learn when science choices support role goals.

Governor

- Tensor-first role.
- Reads `GoalVector.build_focus`, city plan memory, and legal city actions.
- LLM should not micromanage production each turn.

Engineer

- Tensor-first role.
- Reads expansion goals, reserved settler targets, and improvement plans.
- Best early POC: `settle_3_cities_30t_v1`.

Military

- Tensor-first role with urgency shaping.
- Reads fronts, visible enemy pressure, and diplomat stance.
- Best early POC: `survive_two_civ_attack_40t_v1`.

Arbiter

- The only component allowed to emit env actions.
- Should receive all role proposals, source labels, role scores, urgency, and
  current goals.
- Future learned arbiter should be trained as a centralized critic/gating
  model, not as an unstructured LLM judge.

## Interface Additions To Make Next

Keep these typed and optional:

```python
Proposal.extra = {
    "source": "tensor_policy" | "llm" | "heuristic" | "utility",
    "intent_id": str,
    "predicted_value": float,
    "safety_score": float,
    "commitment_id": str | None,
    "target": {"ctrl_type": str, "actor_id": Any} | None,
}
```

Blackboard additions:

```python
beliefs: dict
commitments: dict
reserved_actors: set
fronts: dict
city_plans: dict
```

Do not add these as free-form text blobs. The point is to let LLM agents reason
at a high level while tensor agents consume compact, stable features.

## Scaling Rules

- Never call an LLM inside every env step.
- Cache LLM outputs by state signature.
- Keep prompts short and structured.
- Keep env action legality outside the LLM.
- Prefer typed summaries over transcript memory.
- Use traces as the interface between research, debugging, and training.
- Measure source share, fallback share, invalid output rate, and arbiter
  disagreement rate before optimizing reward.

## Acceptance Criteria

The configuration is working when:

- Every final env action has a trace source.
- No final action is outside legal actions.
- LLM goals update when LLM mode is enabled.
- Tensor policies return legal strings against real observations.
- Heuristic fallback is visible in metrics, not silent.
- POC minigames can isolate expansion, defense, and science coordination.
- League evaluation can reproduce at least one known failure mode and one
  counter-policy.

## Concrete Next Implementation Order

1. Add commitments, fronts, city plans, and reserved actors.
2. Extend `Proposal.extra` producers with `predicted_value` and `safety_score`.
3. Add an arbiter replay logger: proposal set, chosen index, reward delta.
4. Feed `foreign_relations` into tensor encoders as compact features.
5. Train a learned arbiter as a centralized gating model.
6. Add MAPPO-style centralized value head for role-policy training.
7. Add a small policy population per role and an evaluation matrix.
8. Add LLM belief updates for diplomacy and opponent intent.
9. Add SayCan-style fusion only after traces prove calibration.
