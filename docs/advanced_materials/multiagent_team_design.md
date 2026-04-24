# Per-Civ Multiagent Team: LLM + Tensor Agents

## Goal
Give every civilization its own *team* of specialized agents that cooperate to play the
game. Slow, expensive LLM reasoning handles high-level strategy and diplomacy; fast
tensor RL policies handle tactical decisions (units, cities, tech). A coordinator routes
decisions to the right specialist and an arbiter picks one env-legal action per step.

## Roles on each civ's team

| Role | Backend | Decision cadence | Responsibility |
|---|---|---|---|
| **Strategist** | LLM | every N turns (e.g. 5) | Produces a `GoalVector`: expansion vs. tech vs. military vs. diplomacy weights, target enemy, long-horizon plan. |
| **Diplomat** | LLM | when `dipl` actions available or turn boundary | Treaties, trade, war/peace, messages. Consumes Strategist stance. |
| **Military Commander** | Tensor RL | every step an attack-capable unit is actable | Combat, maneuver, sieges. Uses tensor baseline `unit_id` + `unit_action_type` heads filtered to military units. |
| **Engineer / Explorer** | Tensor RL or heuristic | every step a settler/worker/scout is actable | Settle sites, terrain improvements, exploration. |
| **City Governor** | Tensor RL | every step a city is actable | Production queue, workers, buildings. Uses `city_id` + `city_action_type` heads. |
| **Science Advisor** | LLM-light / heuristic | each tech decision | `tech_action_type`. Follows Strategist priority. |
| **Economy Advisor** | heuristic (upgrade to RL) | each gov decision | `gov_action_type`: tax rates, government form. |

## Control flow per env step

```
observation, info  ->  Coordinator
   |
   |  every N turns -> Strategist(LLM) -> GoalVector  (cached)
   |
   v
Coordinator classifies info['available_actions'] by role
   |
   v
Each role proposes one (ctrl_type, actor_id, action_name, score)
   |
   v
Arbiter picks the single highest-priority proposal
   |
   v
env.step( (ctrl_type, actor_id, action_name) )
```

- The env action interface is one (ctrl_type, actor_id, action) per step — see
  `src/civrealm/random_game.py`. So the arbiter always emits exactly one tuple, even
  though many roles proposed in parallel.
- The Strategist is *not* in the hot loop. It runs on a timer/turn-boundary, writes to a
  shared `TeamBlackboard`, and the tactical roles read goals from the blackboard.

## Shared blackboard (`TeamBlackboard`)

Fields written by Strategist, read by every role:

- `expansion_weight`, `military_weight`, `tech_weight`, `diplomacy_weight` in [0,1]
- `primary_rival_player_id` (nullable)
- `tech_focus`: list of techs in priority order
- `stance[player_id]`: one of `peace | neutral | hostile | allied`
- `build_focus`: ordered list of city improvements
- `notes`: free-form LLM justification (for logs, not policy)

These weights bias the arbiter's priority so the team *feels* directed rather than
a loose crowd.

## Arbiter priority formula

```
priority(proposal) = role_base[role]
                   + goal_bias(role, blackboard)
                   + urgency(actor, info)
                   + score_from_role_policy
```

Example: if `blackboard.military_weight = 0.8` and an enemy unit is adjacent to a city,
the Military role's proposal easily beats a routine Governor build queue.

## Training plan

1. **Bootstrap** — run with heuristic role policies + LLM Strategist/Diplomat. Collect
   trajectories. This alone beats the built-in Freeciv AI on many seeds.
2. **Role RL warm-up** — train City Governor and Military RL heads *separately* against
   frozen teammates. Reuse the tensor baseline's shared encoder so each role reads the
   same world embedding but has its own action heads.
3. **League self-play** — multiple CivTeam variants (aggressive, scientific, builder)
   play a round-robin; winners' weights seed the next generation.
4. **Coordinator learning** — replace the fixed priority formula with a small learned
   arbiter trained on the replay of (proposals, chosen action, civ reward).
5. **Strategist distillation** — once the LLM Strategist has produced enough
   `(state -> GoalVector)` pairs, train a cheap neural Strategist to replace most LLM
   calls; keep the LLM only for rare long-horizon replans and diplomacy.

## Rewards

- Civ-level shared reward: score delta (`get_reward` in `civ_controller.py`).
- Role-level shaped rewards so training signal is dense:
  - Governor: city growth + production per turn.
  - Military: enemy units killed − own losses, cities captured.
  - Engineer: tiles improved, new city sites founded with good yields.
  - Diplomat: treaties signed net of broken ones, trade income.
- Coordinator bonus for proposing actions that the arbiter ultimately picks and that
  improve civ reward (credit assignment via replay).

## Files

See `src/civrealm/multiagent/` — this is the runnable skeleton. Each role has a
heuristic default so the team runs today without trained weights or an LLM API key.
Swap heuristics for tensor policies (`role.policy = TensorPolicy(...)`) and the LLM
Strategist (`team.strategist = LLMStrategist(...)`) as those components become
available.
