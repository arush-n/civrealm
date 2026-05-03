# CivTeam: LLM (Ollama) + NN per-civ multiagent system

Package: `src/civrealm/civ_team/`
References: `llm_agents/civrealm-llm-baseline/`, `tensor_agents/civrealm-tensor-baseline/`

For the concrete interaction contracts between roles, proposals, blackboard
memory, LLM calls, neural policies, and the final env action tuple, see
`docs/advanced_materials/civ_team/runtime/interaction_contracts.md`.

## Roles

| Role | Backend | Cadence | Module |
|---|---|---|---|
| Strategist | Ollama LLM (JSON mode) | every 5 turns | `roles/strategist.py`, `llm/strategist_adapter.py` |
| Diplomat | Ollama LLM | when dipl/player actions available | `roles/diplomat.py`, `llm/diplomat_adapter.py` |
| Military | PyTorch NN policy | every step with combat unit actable | `roles/military.py`, `nn/policies.py::MilitaryPolicy` |
| Engineer / Explorer | PyTorch NN policy | every step with settler/worker/scout actable | `roles/engineer.py`, `nn/policies.py::EngineerPolicy` |
| City Governor | PyTorch NN policy | every step with city actable | `roles/governor.py`, `nn/policies.py::GovernorPolicy` |
| Science | Ollama LLM (optional) / heuristic | each tech decision | `roles/science.py`, `llm/science_adapter.py` |
| Economy | heuristic | each gov decision | `roles/economy.py` |

## Control flow

```
obs, info -> Coordinator -> [each role proposes 0..N Proposals]
                           -> Arbiter.pick(proposals, blackboard)
                           -> one (ctrl_type, actor_id, action_name)
                           -> env.step
```

- `TeamBlackboard` holds the `GoalVector` written by the Strategist.
- `Arbiter` combines role-base priority + goal bias + urgency + role score.
- Each tactical role runs in the hot loop; Strategist runs every N turns.

## Ollama

Default: `http://localhost:11434`, model `qwen3.5:2b`. No API key needed.
Override with `CIVTEAM_OLLAMA_HOST` or `CIVTEAM_OLLAMA_MODEL` if your local
Ollama model has a different name, for example `llama3.2:3b`.
Install & pull once:

```
ollama pull qwen3.5:2b
```

Adapters (`llm/ollama_client.py`) hit `/api/chat` with `format: "json"` so
replies parse cleanly into `GoalVector` / action picks. Timeout is 60s; a
request failure is caught by the role and falls back to heuristic.

## NN policies

Requires PyTorch in the active environment.

- Shared `SharedEncoder` (MLP over 16 summary features incl. goal weights).
- Per-role `RolePolicyHead` with a rolling string-vocabulary: unknown actions
  get a new id on first encounter, bounded by `vocab_cap=512`.
- Selection is masked-softmax over legal action ids.
- `nn/train.py` has a minimal REINFORCE loop that trains one role against
  frozen heuristic teammates. Upgrade to PPO by following
  `tensor_agents/civrealm-tensor-baseline/civtensor/algorithms/ppo.py`.

## Benchmarks

`benchmarks/scenarios.py` defines `heuristic`, `ollama_strategist`,
`ollama_full`, `nn_governor`, `hybrid`. Run:

```
python -m civrealm.civ_team.benchmarks.run_benchmark \
  --scenarios heuristic ollama_strategist hybrid \
  --episodes 3 \
  --out civ_team_benchmark.json
```

Metrics tracked per episode: final turn, peak cities/units, cumulative reward,
role action share, terminated vs truncated. Aggregates written to JSON.

## How to run a single game

```
python -m civrealm.civ_team.run_team --mode heuristic
python -m civrealm.civ_team.run_team --mode ollama_full
python -m civrealm.civ_team.run_team --mode hybrid
```

## Training one role

```
python -m civrealm.civ_team.nn.train --role governor --episodes 8
python -m civrealm.civ_team.nn.train --role military --episodes 8
```

## Roadmap

1. Replace the hand-crafted encoder with a transformer over unit/city
   sequences (copy from `tensor_agents` reference, keep role-head split).
2. Swap REINFORCE for PPO. Train each role separately, then joint fine-tune.
3. Add a learned Arbiter (small NN over proposals) trained on replay where the
   picked action's follow-up reward is high.
4. Distill the Ollama Strategist into a cheap NN Strategist using
   `(state, GoalVector)` pairs logged from Ollama runs.
5. Self-play league with CivTeam variants (aggressive, scientific, builder).

## Note

The earlier `src/civrealm/multiagent/` scaffold is superseded by this package
and can be removed.
