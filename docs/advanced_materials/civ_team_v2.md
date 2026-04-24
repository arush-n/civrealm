# CivTeam v2: improved swarm multiagent system

Delta over v1 (`civ_team_architecture.md`). Upgrades the 2024-era paper
pattern with: set-transformer encoder, text-embedded action scoring,
goal-conditioned RL, PPO+GAE, async LLM with caching, learned arbiter, and a
role-curriculum of training environments.

## What changed

| Concern | v1 | v2 |
|---|---|---|
| State encoder | 16-feature MLP | Set-transformer over units/cities/others + scalars |
| Action space | Rolling string->id vocab | Text-token embedding + dot-product scorer (zero-shot) |
| LLM → RL link | Arbiter priority bias | **Goal-conditioning** inside each role policy |
| Trainer | REINFORCE | PPO + GAE + value clip + KL early-stop |
| LLM latency | Blocks hot loop | Async background thread + state-hash LRU cache |
| Arbiter | Hand-tuned priority formula | Learned NN (blends with heuristic) |
| Training envs | Full game only | Curriculum across role-specific minitasks |
| Extensibility | Fixed role set | Custom minigame registry for new training scenarios |

## Module map

```
src/civrealm/civ_team/
  envs/
    role_curriculum.py      # role -> minitask mapping, CurriculumStage, default_curriculum
    role_env.py             # RoleMinitaskEnv: filtered minitask for one role
    custom_minigames.py     # MinigameSpec + MINIGAME_REGISTRY (register new scenarios)
  nn/
    set_transformer.py      # CivSetEncoder: attention over entity sets
    action_embedder.py      # ActionTextEncoder + ActionScorer (tokenized action embed)
    goal_conditioning.py    # GoalConditionedPolicy: state + goal + action text -> logits
    policies.py             # (v1) Rolling-vocab MLP policies — kept for continuity
    encoder.py              # (v1) 16-feature MLP — used by v1 policies
    train.py                # (v1) REINFORCE skeleton
  train/
    ppo.py                  # PPOConfig, PPOTrainer, Trajectory, GAE
    curriculum_runner.py    # run_curriculum(role=..): PPO through default_curriculum
    league.py               # Self-play round-robin between CivTeam variants
  llm/
    async_strategist.py     # AsyncStrategist: non-blocking planner
    cache.py                # LRUCache, state_signature, memoize
    critic.py               # OllamaCritic: per-proposal adjustment dict
  coord/
    learned_arbiter.py      # LearnedArbiter (subclass of Arbiter), replay trainer
```

## New control flow

```
per step:
  obs, info -> each role.propose(ctx)                   # same as v1
           -> [Proposals]
           -> (optional) OllamaCritic.adjust(...)        # tight calls only
           -> LearnedArbiter.pick(...)                   # NN-scored priority
           -> env.step(action)

per N turns:
  AsyncStrategist.plan(ctx)  # background thread; cache keyed by state signature
      -> GoalVector on blackboard

per role policy forward:
  state = CivSetEncoder(units, cities, enemies_u, enemies_c, scalars)
  goal  = encode_goal(blackboard.goals)
  h     = fuse(state, goal)
  scores = ActionScorer(h, ActionTextEncoder(legal_actions))
  action = sample(scores)  +  value_head(h)
```

## Training pipeline

Curriculum per role:
```
python -m civrealm.civ_team.train.curriculum_runner --role governor
python -m civrealm.civ_team.train.curriculum_runner --role military
python -m civrealm.civ_team.train.curriculum_runner --role engineer
```
Each stage advances once mean reward over the last `eval_window` beats
`advance_threshold`. Checkpoints save per stage in `ckpts/civ_team/`.

Full-game evaluation + league:
```python
from civrealm.civ_team.train import LeagueConfig, run_league
cfg = LeagueConfig(variants={
    "heuristic":  lambda: CivTeam(),
    "ollama":     lambda: CivTeam(strategist_llm=OllamaStrategist()),
    "trained":    lambda: build_trained_team(ckpt_path="ckpts/civ_team"),
})
results, standings = run_league(cfg)
```

## Designing a new minigame

1. Write a `MinigameSpec` in `envs/custom_minigames.py` (or a side module that
   calls `register_minigame`):
```python
register_minigame(MinigameSpec(
    id="coalition_defense_v1",
    description="Military: survive a 3-civ coalition attack for 40 turns.",
    env_factory=_fc_factory("battle_defend_city", "hard"),
    reward_fn=lambda obs, r, info: r + 0.01 * info.get("turn", 0),
    done_fn=lambda obs, info, step: info.get("turn", 0) >= 40,
    max_steps=1200,
))
```
2. Add it to a curriculum stage's `custom` list or reference its id directly.

For scenarios that need a specific start state, place a Freeciv savegame in
the server's `saves/` and either add a new `MinitaskType`, or load it via
`civ_controller.set_parameter('debug.load_game', ...)` in an `init_fn`.

## Hybrid LLM+RL rationale

- Strategist runs slow but rare (every N turns, async). Its `GoalVector`
  encodes long-horizon intent.
- Each RL role reads that vector as a *conditioning input* in its forward
  pass. So when the Strategist shifts from "expansion" to "military", the
  RL policies shift action distributions without retraining.
- This is the core multiagent-coordination mechanism: one language model
  sets policy, many neural networks execute.

## What to look at in the references

- `tensor_agents/civrealm-tensor-baseline/civtensor/models/agent.py` — we
  kept the transformer-over-sets idea but split heads per role and made
  action scoring text-based.
- `tensor_agents/civrealm-tensor-baseline/civtensor/algorithms/ppo.py` — our
  PPO borrows the clip+value-clip+entropy structure.
- `llm_agents/civrealm-llm-baseline/agents/prompt_handlers/` — role-scoped
  prompt patterns; good starting points when writing custom per-role prompts.

## Known limitations (to improve next)

- Map branch not yet in the encoder (CNN over rasterized map is straightforward
  to add when the raw obs is available end-to-end).
- Replay buffer is per-rollout; no prioritized replay across stages.
- Arbiter trained supervised from choose-then-reward logs; upgrade to policy
  gradient over arbiter choices once the logging pipeline is in place.
- No LoRA adapters on the local Ollama model yet. For role-specialized LLMs,
  fine-tune tiny adapters per role on the prompt_collections corpus.
