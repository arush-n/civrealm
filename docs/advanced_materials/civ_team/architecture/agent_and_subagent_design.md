# CivTeam Agent And Subagent Design

## Goal

CivTeam is a multiagent AI system, not one monolithic policy. The design target
is a civilization organization:

```text
LLM agents = political / strategic cognition
Tensor agents = embodied execution over legal Freeciv actions
Advisor subagents = cheap specialist compression
Coordinator / arbiter = shared-state routing and final action selection
```

The implementation surface is now machine-checkable in:

```text
src/civrealm/civ_team/architecture/agent_design.py
```

## Design Rule

Use the cheapest agent type that can solve the decision.

```text
long-horizon, semantic, sparse, diplomatic, high-ambiguity -> LLM
short-horizon, repeated, legal-action selection, spatial/entity-heavy -> tensor
deterministic summary/compression -> advisor
coordination/final selection -> system component
```

This keeps compute bounded while preserving strategic intelligence.

## Freeciv Surface Map

| Agent | Type | Freeciv Surface | Why |
|---|---|---|---|
| strategist | LLM brain | no direct ctrl type | Sets civilization goals, rivals, stance, tech/build focus. |
| diplomat | LLM actor | `dipl`, `player` | Treaty actions are semantic/game-theoretic and sparse. |
| science | LLM actor | `tech` | Tech choices are symbolic and long-horizon. |
| military | tensor executor | `unit` | Repeated tactical unit choices; should be fast and legal. |
| engineer | tensor executor | `unit` | Settlers/workers/exploration are repeated embodied choices. |
| governor | tensor executor | `city` | City production is repeated structured action selection. |
| economy | tensor executor | `gov` | Rates/government are low-dimensional executor controls. |
| utility | heuristic fallback | all ctrl types | Safety net only; monitored by fallback counters. |
| advisors | rule/subagent | no direct ctrl type | Compress state; never own env actions. |
| coordinator | system router | no direct ctrl type | Builds shared role context and gathers proposals. |
| arbiter | system selector | final env boundary | Chooses one legal proposal and hands it to env. |

## Swarm Usage

We use Swarm-style semantics locally, not as a heavy external runtime. The
useful primitives are:

```text
agent instructions
read-only tools
allowed handoffs
subagent calls
```

Current Swarm roles:

```text
strategist, diplomat, science
```

Current non-Swarm roles:

```text
military, engineer, governor, economy, utility, advisors, coordinator, arbiter
```

Why:

- LLM roles benefit from tools because they need compact facts: relations,
  fronts, memory, strategic flags, and advisor reports.
- Tensor roles should not call Swarm. They need dense tensors and legal action
  masks, not expensive language deliberation.
- Advisors should not be Swarm agents by default. They are cheap deterministic
  compressors invoked by LLMs or the coordinator.

Swarm is effective only if it changes useful context while preserving grounding:

```text
effective_swarm =
  tool_calls > 0
  and no tensor role uses swarm
  and LLM outputs produce legal/grounded downstream decisions
```

## Research Grounding

This split combines several known patterns:

- CTDE multi-agent RL: centralized information helps training/evaluation while
  actors remain role-local at execution time.
- MADDPG: actor policies can be decentralized while critics or context use
  broader multiagent state.
- ReAct: LLMs should reason through observation/tool/action loops, not
  hallucinate unsupported decisions.
- AutoGen-style multi-agent conversation: LLM agents can coordinate via tools
  and message passing, but we keep this local and typed for reproducibility.
- Voyager-style embodied agents: environment feedback and reusable skills matter,
  but all actions must remain grounded in legal env affordances.

Sources:

- https://arxiv.org/abs/1706.02275
- https://arxiv.org/abs/2210.03629
- https://arxiv.org/abs/2308.08155
- https://arxiv.org/abs/2305.16291

## Per-Agent Detail

### Strategist

Type: `llm_brain`

Reads:

```text
env.state, foreign_relations, fronts, subagent_reports, memory
```

Writes:

```text
brain.goal, memory.event
```

Uses Swarm because strategic decisions need tools and subagent reports. It must
not emit Freeciv actions directly.

Validation:

```text
goal_source.llm or goal_source.heuristic is visible
downstream role/action distribution changes when goal weights change
```

### Diplomat

Type: `llm_actor`

Freeciv controls:

```text
dipl, player
```

Uses Swarm because treaty decisions require relation facts, reciprocity,
threat/trust state, and grounding checks. It may produce exact legal actions,
but invalid or ungrounded actions must fall back visibly.

Validation:

```text
no ungrounded concessions to hostile rivals
source label preserved as llm or fallback heuristic
```

### Science

Type: `llm_actor`

Freeciv controls:

```text
tech
```

Uses Swarm because tech choices are symbolic and long-horizon, but the output
must match an exact legal tech action.

Validation:

```text
chosen tech in legal list
research_planner/economy_planner context appears in prompt/tool context
```

### Military

Type: `tensor_executor`

Freeciv controls:

```text
unit
```

Does not use Swarm. It reads goal/front/foreign state and chooses legal unit
actions. The right training route is goal-conditioned tensor policy plus
counterfactual command sensitivity.

Validation:

```text
source=tensor_policy or heuristic
tensor.context exists
legal unit action returned
```

### Engineer

Type: `tensor_executor`

Freeciv controls:

```text
unit
```

Owns civilian unit behavior: settlers, workers, roads, mines, exploration. It
intersects with strategist through expansion goals and city_plan through
production pressure.

Validation:

```text
settlement_planner handoff reaches engineer
build-city/worker choices track expansion pressure
```

### Governor

Type: `tensor_executor`

Freeciv controls:

```text
city
```

Owns production. It should receive city plans and goals, then execute exact
legal city actions.

Validation:

```text
city_plan handoff reaches governor
selected production is legal and goal-aligned
```

### Economy

Type: `tensor_executor`

Freeciv controls:

```text
gov
```

Owns tax/science/luxury/government controls. It is tensor/heuristic because the
action space is small and repeated.

Validation:

```text
budget choices track tech/military posture
```

## Advisor Subagents

Advisors are not "little LLMs" by default. They are cheap, inspectable
compressors:

```text
threat_map -> fronts
settlement_planner -> expansion posture
defense_planner -> defensive posture
research_planner -> tech queue
economy_planner -> budget posture
city_plan -> city-local production focus
interaction_budget -> LLM routing flags
```

They can be called by the coordinator every turn or by Swarm LLM roles during
context construction. They should not emit env actions.

## Freeciv Manual Grounding

Runtime agent context now includes cited Freeciv mechanics from:

- Freeciv Multiplayer Manual: victory balance, turn structure, and movement
  point tempo.
- Freeciv Cities manual: settlers create cities, cities convert worked land into
  expansion, technology, and warfare capacity, and undefended cities can be
  captured.
- Freeciv Economy manual: city production supports units first, then builds the
  selected unit/building/wonder; settlers also cost a citizen.
- Freeciv Introduction research section: technologies have dependencies and
  unlock units, buildings, wonders, and governments.
- Freeciv Diplomacy manual: contact precedes diplomacy, embassies provide
  intelligence, and representative governments may constrain war escalation.
- Freeciv Government manual: government affects rates, support, happiness,
  trade, corruption, and war pressure.

Implementation:

```text
knowledge/freeciv_manual.py
  -> compact_manual_card(agent)
  -> government.context.manual_briefing
  -> swarm tool: freeciv_manual
  -> parent_manual_context(parent, direct_subagents)
```

This means each agent receives mechanics relevant to its jurisdiction, not a
full manual dump. Parent LLM agents also receive one-layer descriptions of the
subagents they may call:

```text
strategist -> settlement_planner, defense_planner, research_planner, economy_planner
diplomat   -> defense_planner
science    -> research_planner, economy_planner
leader     -> cabinet subdepartments
```

The references are grounding constraints, not hidden action authority. Legal
Freeciv action masks, ownership contracts, source governance, and the arbiter
still decide what can reach the environment.

## What We Should Measure

1. Coverage:

```text
all Freeciv ctrl types have a primary acting role
```

2. Grounding:

```text
all selected actions are legal and traceable to one role/source
```

3. Swarm utility:

```text
LLM roles use tools, tensor roles do not
```

4. Handoff quality:

```text
env -> coordinator -> role -> arbiter -> env chain exists
```

5. Counterfactual sensitivity:

```text
same obs + different goal should change tensor preferences
```

6. Civilization coherence:

```text
strategist goal, advisor reports, tensor actions, and diplomacy all point in a
consistent direction over multiple turns
```

The current registry and tests are intentionally conservative: they prove the
architecture matches the intended division of labor before we spend compute on
training.
