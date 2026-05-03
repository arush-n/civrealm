# Agent-Civ Arena POCs

These specs describe low-compute civ-vs-civ set pieces for
`civrealm.civ_team.envs.civ_arena`.

They are intentionally small. The goal is to test whether complete agent
civilizations coordinate roles against another civilization before moving back
to full Freeciv/Docker runs.

Suggested checks:

- `balanced_duel.json`: sanity check whole-civ role coverage.
- `settler_race.json`: expansion/governor/engineer coordination.
- `border_war.json`: diplomacy/military/economy coupling.

Example:

```python
import json
from civrealm.civ_team.envs.civ_arena import (
    MultiCivArenaEnv,
    ScriptedArenaCivAgent,
    scenario_from_dict,
)

scenario = scenario_from_dict(json.load(open("proof_of_concepts/agent_civ_arenas/balanced_duel.json")))
env = MultiCivArenaEnv(scenario)
trace = env.rollout({
    0: ScriptedArenaCivAgent("expansion"),
    1: ScriptedArenaCivAgent("military"),
})
```
