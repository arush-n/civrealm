# CivTeam Design Theory And Proof Sketches

This note explains why CivTeam separates ownership, swarm-style LLM routines,
tensor policies, memory, and arbitration the way it does. These are proof
sketches for engineering invariants, not claims that the game-playing policy is
optimal.

## Research Anchors

| Source | Design Borrowed |
|---|---|
| [SayCan](https://arxiv.org/abs/2204.01691) | Fuse language intent with grounded action affordance instead of trusting language alone. |
| [OpenAI Swarm](https://github.com/openai/swarm) | Use lightweight agents, tools, and handoffs as orchestration primitives; keep state under local control. |
| [ReAct](https://arxiv.org/abs/2210.03629) | Treat environment interaction as observe/tool/act loops. |
| [Reflexion](https://arxiv.org/abs/2303.11366) | Keep feedback in memory to improve later decisions without immediate weight updates. |
| [Voyager](https://arxiv.org/abs/2305.16291) | Use persistent skill/state memory and self-verification over embodied feedback. |
| [LLaRP](https://arxiv.org/abs/2310.17722) | Validate language-conditioned policies through actual environment interactions. |
| [CICERO](https://www.mit.edu/~gfarina/2022/cicero/) | Separate strategic reasoning, dialogue/diplomacy, and game-grounded action. |
| [FeUdal Networks](https://arxiv.org/abs/1703.01161) | Use manager/worker time-scale separation for long-horizon goals and primitive actions. |
| [Options](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf) | Treat roles/subagents as temporally abstract option-like controllers. |
| [MAPPO](https://arxiv.org/abs/2103.01955) | Centralized training signals can coexist with decentralized execution roles. |
| [VDN](https://arxiv.org/abs/1706.05296) and [QMIX](https://jmlr.org/papers/v21/20-081.html) | Decompose multi-agent value and share only the information needed for coordination. |

## Objects

Let the live CivTeam state be:

```text
s_t = (obs_t, info_t, B_t)
B_t = (g_t, R_t, F_t, C_t, M_t, H_t)
```

where:

- `g_t` is the strategist `GoalVector`.
- `R_t` is `foreign_relations`.
- `F_t` is `fronts`.
- `C_t` is `city_plans`.
- `M_t` is namespaced memory.
- `H_t` is recent event/history trace.

The environment only accepts:

```text
a_t = (ctrl_type, actor_id, action_name) in A_t
```

Each role `r` owns a disjoint action domain `A_t^r` except for the explicit
`utility` fallback:

```text
A_t^r cap A_t^q = empty for r != q, r,q != utility
```

The LLM role policy and tensor role policy are:

```text
q_phi^r(a | s_t)     LLM exact-action distribution
pi_theta^r(a | s_t)  tensor policy distribution
```

Both are clipped to legal owned actions:

```text
support(q_phi^r) subseteq A_t^r
support(pi_theta^r) subseteq A_t^r
```

## Invariant 1: Single Env Action

Claim:

```text
forall t, CivTeam.act(s_t) returns None or exactly one a_t in A_t.
```

Proof sketch:

1. Roles produce zero or more `Proposal` records, not env mutations.
2. `Coordinator` filters invalid ownership before arbitration.
3. `Arbiter.pick` returns at most one proposal.
4. `CivTeam.act` converts only that chosen proposal to the env tuple.
5. Therefore no role can emit multiple env actions in one env step.

This is why all LLM/tensor interaction happens before the env boundary.

## Invariant 2: No Sideways Overwrite

Shared fields have unique writers:

```text
owner(goals)=strategist
owner(foreign_relations)=env
owner(fronts)=threat_map
owner(city_plans)=city_plan
owner(strategic_flags)=interaction_budget
```

Memory namespaces are first-writer-owned by default:

```text
write(namespace, key, writer_j) succeeds only if
owner(namespace) in {None, writer_j}
```

Claim: one sub-agent cannot silently overwrite another sub-agent's state.

Proof sketch:

1. Shared blackboard writes go through `TeamBlackboard.set_shared_state`.
2. The method checks `writer == owner(field)`.
3. Namespaced memory writes go through `AgentMemoryStore.upsert`.
4. The store rejects a cross-writer update unless explicitly marked shared.
5. Rejections increment metrics and log events.

The result is a directed information graph: raw state and role-local inference
move upward into shared summaries; specialists read shared summaries but do not
mutate each other.

## Invariant 2B: Persona Memory Mutates But Stays Grounded

For a controlled episode `e`, the LLM memory processor receives one shared
civilization identity plus one declared persona perspective:

```text
identity = Ada Compact
persona_i = (voice_i, doctrine_bias_i, divergence_axis_i)
```

Every persona is allowed to diverge only along its `divergence_axis`; the shared
identity stays constant across the council. The processor receives only
grounded facts:

```text
x_e = (scenario, objective, chosen_style, reward, sim_details, lineage_e)
m_e = LLM_persona(identity, persona_i, x_e)
```

The memory is allowed to change natural-language wording, tone, salience, and
doctrine bias:

```text
m_e = (kind, text, lesson, tone, salience, style_bias, facets)
```

but it is not allowed to become unbounded free text. The stored memory is:

```text
store(m_e) =
  ground(naturalize(compact(diversify(m_e, lineage_e))), sim_details)
```

where:

```text
ground rejects unsupported conquest claims and invalid city-count claims
naturalize rejects label prefixes, bullet-like text, and schema labels
compact rewrites text longer than the retrieval budget
diversify rewrites near-duplicates into pattern updates
```

This follows Reflexion and Voyager's idea that language memory can improve
later behavior without weight updates, but adds an engineering constraint:
memory is evidence, not authority. It can bias future doctrine selection only
after retrieval combines similarity, salience, and realized reward:

```text
retrieval_score(m, s_t) = 0.65 * sim(m, s_t) + 0.35 * salience(m)
doctrine_score(d) += reward_weight(m) + style_bias_m[d]
```

Therefore small local models can develop personality-like divergence over time,
but the divergence is intentional, shared-identity-aligned, auditable, and
bounded by environment facts rather than hidden prompt drift.

## Invariant 2C: Ecosystem Separation With Macro-Only Politics

CivTeam can contain many agents without becoming a tangled committee if the
agents are modeled as offices:

```text
office_i = (jurisdiction_i, memory_namespace_i, vote_domains_i, env_surfaces_i)
holder_i = (age, tenure, legitimacy, loyalty, risk_tolerance, doctrine_bias)
```

The separation rule is:

```text
env_surfaces_i != empty  => can_vote_i = false
can_vote_i = true        => env_ctrl_type proposals are rejected
memory_namespace_i       is unique
```

This allows CK3-like institutional behavior at the strategic layer while
preserving the Freeciv action contract. A council may choose a macro doctrine:

```text
winner = argmax_p sum_i [
  eligibility(i, domain)
  * voting_weight(holder_i)
  * score_i(p)
]
```

where:

```text
score_i(p) =
  domain_match_i(p)
  + doctrine_bias_i[p.doctrine]
  + 0.5 * identity_alignment(p)
  - 0.35 * risk(p) * (1 - risk_tolerance_i)
```

The winning council decision becomes a handoff:

```text
council_decision -> macro_directive -> tensor_executor_role
```

not an env tuple. Office holders may be replaced over time, but succession
keeps `identity_id`, office jurisdiction, and memory namespace stable. The
person changes; the institution remains.

The live runtime uses the same rule:

```text
GoalVector_raw
  -> council_router
  -> CouncilDecision
  -> GoalVector_routed
  -> macro_directive handoffs
  -> role/tensor proposals
  -> arbiter
  -> env tuple
```

This matches the manager-worker separation in FeUdal Networks, the strategic
reasoning/game-action separation in CICERO, the ReAct constraint that actions
are tool calls at the boundary, and SayCan's idea that semantic intent must be
filtered by affordance before execution.

The small planner agents strengthen this invariant by writing narrow reports
instead of broad blackboard fields:

```text
settlement_planner -> subagent_reports["settlement_planner"]
defense_planner    -> subagent_reports["defense_planner"]
research_planner   -> subagent_reports["research_planner"]
economy_planner    -> subagent_reports["economy_planner"]
```

Large LLM agents call them through `build_swarm_context`, passing a payload:

```text
payload = (requested_by, current_goal, reason)
```

The small planner returns:

```text
report_k = f_k(obs_t, info_t, B_t, payload)
```

and the report becomes read-only prompt/tool context. It is not an env action
and it does not overwrite `goals`, `fronts`, `city_plans`, or
`strategic_flags`.

## Invariant 3: LLM Tool Safety

Swarm tools are read-only with respect to game state:

```text
tool_k(s_t) -> observation summary
```

They may write only diagnostic memory and metrics:

```text
delta_game_state(tool_k) = 0
delta_env(tool_k) = 0
```

Claim: tool use cannot bypass action legality.

Proof sketch:

1. `build_swarm_context` runs only tools in the current agent's allow-list.
2. Tool outputs are prompt context, not env actions.
3. Any LLM action still passes through `coerce_decision`.
4. `coerce_decision` rejects actions not in the legal list.
5. Diplomacy additionally checks game-theory grounding.

This follows Swarm's useful routine/tool/handoff idea while avoiding a hidden
stateful framework inside the game loop.

## Invariant 3b: Large Agents Can Call Small Agents Without Action Leakage

Claim:

```text
large_agent -> small_planner -> report
```

cannot directly change the environment.

Proof sketch:

1. `SwarmAgentSpec.subagents` lists only advisor/planner names.
2. `call_advisor_subagent` invokes `report(...)`, not `propose(...)`.
3. Planner classes return dictionaries and publish `subagent_reports`.
4. The report is exposed through the read-only `subagent_reports` tool.
5. Env mutation still requires a role-owned `Proposal` passing coordinator,
   arbiter, legality checks, and `CivTeam.act`.

Therefore larger agents can gather specialist thinking while action authority
remains with the role/arbiter boundary.

## Invariant 4: Tensor/LLM Bridge Is Informational

Before tensor policy call:

```text
d_t^r = digest(g_t, F_t, C_t, strategic_flags_t, legal_count_t)
```

The policy call remains:

```python
policy.act_unit(ctx, actor_id, legal)
policy.act_city(ctx, actor_id, legal)
```

Claim: the LLM can condition the tensor policy but cannot directly control its
logits.

Proof sketch:

1. LLM/advisors write `g_t`, `F_t`, `C_t`, and flags into blackboard fields.
2. Tensor policy receives `RoleContext`, as before.
3. `agent_bridge` records the digest for traceability.
4. The tensor model computes its own action over `legal`.
5. Output is validated by `coerce_decision`.

So the bridge is a supervised information channel, not an override channel.

## Fusion Objective

For proposal `p_i`, CivTeam computes:

```text
F(p_i | s_t) =
    w_aff log(eps + affordance_i)
  + w_goal <b(role_i), g_t>
  + w_safe safety(p_i, R_t, F_t)
  + w_rel relation(p_i, R_t)
  + w_src reliability(source_i)
  + w_urg urgency_i
  - w_cost compute_cost(source_i)
```

The selected proposal is:

```text
i* = argmax_i [
    base(role_i)
  + <goal_bias(role_i), g_t>
  + 0.25 score_i
  + urgency_i
  + lambda F(p_i | s_t)
]
```

Interpretation:

- SayCan term: `log(eps + affordance_i)` grounds language/plans in feasibility.
- Feudal term: `<goal_bias, g_t>` makes high-level goals influence workers.
- Game-theory term: `safety + relation` prevents legal but strategically
  foolish choices, especially diplomacy concessions under threat.
- Systems term: `-compute_cost` prefers cheap tensor/heuristic calls unless the
  LLM is needed for semantic ambiguity.

Because the final argmax is over already-legal proposals, fusion can change
priority but cannot introduce an illegal action.

## Low-Compute Swarm Model Rule

Swarm LLM roles are routed through:

```text
model_swarm = CIVTEAM_OLLAMA_SWARM_MODEL or qwen3.5:0.8b
```

Default:

```text
strategist, diplomat, science -> qwen3.5:0.8b
```

The goal is not maximum language intelligence per call. The goal is high
turn-throughput with strong grounding:

```text
effective_quality ~= model_quality * grounding_quality * call_frequency
```

For this architecture, `grounding_quality` comes from tools, ownership, memory,
and legality checks, so a smaller model can be useful because it can be called
within tighter turn budgets.

Upgrade path:

```text
if trace shows frequent fallback.invalid_llm or poor strategic diversity:
    raise CIVTEAM_OLLAMA_SWARM_MODEL to qwen3.5:2b
else:
    keep qwen3.5:0.8b and spend compute on tensor/environment rollouts
```

## Testable Claims

The non-compute tests prove plumbing invariants:

- Ownership: roles cannot emit actions outside their domains.
- Memory: cross-writer overwrites are rejected.
- Swarm tools: LLM roles see allowed tool context and denied tools are visible.
- Tensor bridge: tensor policies receive goals/advisor state through context.
- Fusion: proposal score breakdowns are recorded.
- Trace training: JSONL traces become feature vectors without launching Freeciv.

The remaining empirical claims require live smoke traces:

- Whether the strategist's smaller model is strategically good enough.
- Whether tensor policies learn faster from `goals/fronts/city_plans`.
- Whether fusion weights need calibration from real outcome labels.
