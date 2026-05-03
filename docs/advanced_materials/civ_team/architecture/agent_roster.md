# CivTeam Agent Roster

This file is the human-readable roster for CivTeam's current multiagent
government. The executable source of truth is
`src/civrealm/civ_team/architecture/agent_design.py`; this document explains
why each agent exists, what it can do, and how it should affect gameplay.

Current design count from `validate_agent_design()`:

| Category | Count | Contract |
|---|---:|---|
| LLM agents | 3 | Think, plan, choose high-level goals, and choose exact legal diplomacy/science actions. |
| Tensor agents | 12 | Execute legal low-level Freeciv actions from scoped goals, task-board entries, and legal action surfaces. |
| Advisor subagents | 22 | Read scoped state and publish reports; they never emit env actions. |
| System routers/selectors | 9 | Route state, split context, publish task boards, collect proposals, and arbitrate. |
| Fallback agent | 1 | Last-resort legal action provider; should shrink as tensor policies improve. |

The Freeciv env-facing public action shape remains unchanged:

```text
(ctrl_type, actor_id, action_name)
```

## Layered Control Model

| Layer | Agents | Purpose | Env action ownership |
|---|---|---|---|
| Leader/government | `government_leader`, cabinet departments | Choose agenda, doctrine, called departments, scoped context, and tensor task-board pressure. | None |
| LLM brains/actors | `strategist`, `diplomat`, `science` | Interpret game state, memory, manuals, advisors, and political context. | `diplomat` owns `dipl`/`player`; `science` owns `tech`; `strategist` sets goals only. |
| Advisor subagents | planners, tutors, review agents, mood/ambition/succession agents | Compress state into reports and latent requests for parent agents. | None |
| Broad tensor roles | `engineer`, `governor`, `military`, `economy` | Select low-level legal actions in the broad Freeciv control domains. | `unit`, `city`, `gov` |
| Focused tensor subexecutors | settlement, workers, recon, field defense, city growth, city defense, city economy | Attribute each tensor action to a narrower low-level specialist for training and debugging. | Annotated under broad tensor roles |
| Safety/selection | `coordinator`, `arbiter`, `utility` | Collect proposals, select one legal action, and keep a visible emergency fallback. | `utility` can cover all surfaces only as fallback |

## Government And System Agents

| Agent | Type | Role | Abilities | Expected impact |
|---|---|---|---|---|
| `government_leader` | System router | President/dictator/leader of the decision tree. | Reads env frame, goals, memory, latent requests, and legal affordances; writes government plan, scoped contexts, and task board. | Keeps decisions from becoming flat role spam; routes attention to the right departments each turn. |
| `interior_department` | System router | Settlement, workers, roads, land development. | Calls `settlement_planner`, `cartographer_logistics`, `territory_manager`, `city_health_monitor`, `mechanics_tutor`, `strategy_tutor`, `public_mood`, and `city_plan`; routes to `engineer` and `governor`. | Improves early expansion tempo, third-city timing, health-aware city output, and route/worker quality. |
| `defense_department` | System router | Border security and emergency mobilization. | Calls `threat_map`, `intelligence_director`, `defense_planner`, and `diplomacy_review`; routes to `military`, `governor`, and `economy`. | Prevents expansion from ignoring visible threats or rival intent. |
| `science_department` | System router | Research doctrine. | Calls `research_planner`, `strategy_tutor`, and `historian_archivist`; routes to `science` and `governor`. | Aligns tech choice with current bottlenecks and prior doctrine. |
| `treasury_department` | System router | Tax/science rate, production efficiency, solvency. | Calls `economy_planner`, `public_mood`, `interaction_budget`, and `verification_auditor`; routes to `economy` and `governor`. | Keeps economic posture consistent with growth, tech, defense, and audit pressure. |
| `foreign_affairs_department` | System router | Treaties, rivals, reciprocity, reputation. | Calls `threat_map`, `intelligence_director`, `diplomacy_review`, and sometimes `defense_planner`; routes to `diplomat` and `military`. | Grounds diplomacy in beliefs, relations, threat, and game-theoretic reciprocity. |
| `operations_department` | System router | LLM budget, handoff discipline, succession, institutional continuity. | Calls `interaction_budget`, `ambition_broker`, `succession_council`, `verification_auditor`, `mcts_rollout_planner`, `war_games_council`, `historian_archivist`, and `training_director`. | Keeps society, audit, abstract rollout planning, and training loops bounded and visible. |
| `coordinator` | System router | Collect proposals from roles. | Builds one shared `RoleContext`, runs scheduled roles/advisors, filters ownership, and gathers proposals. | Ensures agents share one turn/state view before arbitration. |
| `arbiter` | System selector | Select final proposal. | Scores proposals using role priority, goal bias, urgency, and optional learned/fusion deltas. | Converts many proposals into one legal env action with traceable source. |
| `utility` | Heuristic fallback | Emergency legal fallback. | Picks a legal action when specialists produce no valid proposal. | Should be rare; high usage means tensor/LLM control is weak or missing. |

## LLM Agents

| Agent | Type | Owns | Abilities | Subagents it can call | Expected impact |
|---|---|---|---|---|---|
| `strategist` | LLM brain | Goal vector and civilization directive. | Reads state summary, environment frame, decision context, government plan/context, tensor task board, persona, Freeciv manual, foreign relations, fronts, logistics, city health, territory work orders, opponent beliefs, audits, rollouts, forecasts, doctrine, recent events, and memory. | `settlement_planner`, `cartographer_logistics`, `territory_manager`, `city_health_monitor`, `mechanics_tutor`, `strategy_tutor`, `public_mood`, `ambition_broker`, `succession_council`, `intelligence_director`, `verification_auditor`, `mcts_rollout_planner`, `war_games_council`, `historian_archivist`, `training_director`, `defense_planner`, `research_planner`, `economy_planner` | Produces coherent long-horizon pressure for the rest of the tree without choosing unit/city actions directly. |
| `diplomat` | LLM actor | `dipl`, `player` | Chooses exact legal diplomatic/player actions using relation facts, rival beliefs, treaty context, threat posture, audit context, and memory. | `intelligence_director`, `diplomacy_review`, `defense_planner`, `public_mood`, `verification_auditor` | Makes diplomacy grounded in the current game instead of generic language preferences. |
| `science` | LLM actor | `tech` | Chooses exact legal tech actions from strategic priorities, research planner reports, economy pressure, historical doctrine, and memory. | `research_planner`, `economy_planner`, `strategy_tutor`, `historian_archivist` | Turns long-term doctrine into legal research choices. |

## Broad Tensor Role Agents

These are the env-facing learned executor roles. They should increasingly
replace heuristic behavior as checkpoints become strong enough.

| Agent | Type | Owns | Inputs | Abilities | Expected impact |
|---|---|---|---|---|---|
| `engineer` | Tensor executor | `unit` | Goal vector, opening/directive, city plans, settlement reports, tensor task board, legal unit actions. | Settler movement, city founding, worker improvements, roads, exploration. | Executes physical expansion and map control. |
| `governor` | Tensor executor | `city` | Goal vector, city plans, fronts, tensor task board, legal city production actions. | Production choice for settlers, workers, defenders, growth, economy, science. | Converts strategy into actual city output. |
| `military` | Tensor executor | `unit` | Goal vector, fronts, relations, defense reports, tensor task board, legal unit actions. | Fortify, screen, patrol, attack only when justified, defend cities/settlers. | Makes expansion survivable and avoids idle/suicidal unit behavior. |
| `economy` | Tensor executor | `gov` | Goal vector, economy planner, fronts, legal government/economy actions. | Tax/science/luxury/government controls where exposed by Freeciv. | Aligns macro rates and government posture with doctrine. |

## Focused Tensor Subexecutors

Focused tensor agents are trace and training identities under broad tensor
roles. They do not change the env tuple; they make ownership precise enough to
see which low-level skill needs training.

| Agent | Parent role | Jurisdiction | Directive | Training target | Expected impact |
|---|---|---|---|---|---|
| `settlement_executor` | `engineer` | Settlers and city founding. | Convert expansion orders into legal settler movement or city founding. | Settler-race arena roles and live third-city teacher traces. | Better third-city timing and fewer wasted settler turns. |
| `worker_infrastructure_executor` | `engineer` | Workers, roads, mines, irrigation. | Improve and connect territory without stealing settler duties. | Development minitasks and worker slice traces. | More useful tile improvements after expansion pressure is handled. |
| `recon_executor` | `engineer` | Scouts, explorers, caravans, exploratory units. | Reveal useful map information and route safely. | Exploration slices and anti-backtrack replay. | More contacts/map knowledge with fewer movement loops. |
| `field_defense_executor` | `military` | Combat units and city screens. | Protect cities, screen settlers, and attack only when justified. | Defense slices and border-war arena roles. | Higher survival and better deterrence under threat. |
| `city_growth_executor` | `governor` | Settlers, workers, food growth. | Turn city production orders into growth and expansion outputs. | City-growth arena roles and live expansion traces. | More settlers/workers at the right time. |
| `city_defense_executor` | `governor` | Defensive unit/building production. | Convert threat pressure into defenders, barracks, or walls. | Defense-production trace slices. | Cities respond to real threats without permanently overbuilding military. |
| `city_economy_executor` | `governor` | Science, markets, economic buildings. | Compound research and gold after growth/defense constraints are satisfied. | Economy/science production traces. | Stronger midgame compounding after early expansion stabilizes. |
| `city_micro_executor` | `governor` | City worker-tile assignment. | Uses city work/unwork actions only when a checkpoint explicitly declares trained tile-micro support. | Size-one growth incubation traces and seed818 slow-start diagnostics. | Lets slow starts grow toward the third settler without exposing untrained tile micro by default. |

## Advisor Subagents

Advisor subagents are non-acting. Their job is to turn large game state into
small, relevant reports that parents and tensor agents can consume without
context overload.

| Agent | Called by | Role | Abilities | Expected impact |
|---|---|---|---|---|
| `threat_map` | Coordinator, strategist, diplomat, defense, foreign affairs | Front model. | Compresses opponent relations and visible enemy pressure into max threat, trust, primary rival, hostile players, and defense posture. | Makes military, diplomacy, and defense production respond to actual rivals. |
| `settlement_planner` | Strategist, interior | Expansion planner. | Detects city count, settler actions, worker actions, target city pressure, and build keywords. | Pushes engineer/governor toward settlers/workers when expansion is slow. |
| `cartographer_logistics` | Strategist, interior | Spatial logistics planner. | Compresses map visibility, movement, settler, worker, route risk, and frontier affordances into a logistics plan. | Gives engineer/governor map-aware pressure without hardcoding individual moves. |
| `territory_manager` | Strategist, interior | Low-level territory work-order planner. | Splits legal unit affordances and map visibility into frontier, route, worker, and scouting work orders. | Gives focused engineer executors concrete territorial priorities without selecting unit actions. |
| `city_health_monitor` | Strategist, interior, treasury | City health and population monitor. | Reads city size, food/happiness/disease-like fields, and legal city options; emits risk and option categories. | Warns governor/tensor policies about starvation, unrest, disease/pollution, and overpopulation pressure without scripting production. |
| `mechanics_tutor` | Strategist, interior | Freeciv mechanics hint source. | Produces high-level mechanics hints and latent requests, especially for early expansion bottlenecks. | Gives LLMs grounded game context without hardcoding env actions. |
| `strategy_tutor` | Strategist, science, interior | Long-horizon doctrine critic. | Asks strategic questions about expansion timing, defense risk, and tech bottlenecks. | Forces parent agents to reason about future payoff, not only immediate legality. |
| `public_mood` | Strategist, diplomat, treasury, interior | Domestic legitimacy monitor. | Tracks consent, slow-growth frustration, emergency pressure, and legitimacy implications. | Adds society pressure while keeping it bounded and non-acting. |
| `ambition_broker` | Strategist, operations | Political ambition monitor. | Surfaces ambitious or low-loyalty office holders and faction pressure. | Makes personality divergence visible without allowing unbounded sabotage. |
| `succession_council` | Strategist, operations | Continuity and turnover monitor. | Detects office-holder age, legitimacy, ambition, loyalty, and succession risk. | Keeps regime changes intentional and traceable. |
| `intelligence_director` | Strategist, diplomat, defense, foreign affairs | Rival belief and intent model. | Builds CICERO-style rows for stance, trust, threat, visible units/cities, belief posture, uncertainty, and negotiation posture. | Makes diplomacy and defense respond to likely rival incentives rather than a single threat score. |
| `verification_auditor` | Strategist, diplomat, treasury, operations | Outcome/source auditor. | Checks city progress, fallback rate, model action count, latest action source, government plan, and subagent evidence. | Converts "the trace is legal" into "the architecture is making visible progress or warning when not." |
| `mcts_rollout_planner` | Strategist, operations | Bounded abstract agenda forecaster. | Runs cheap deterministic forecasts over expand/grow/improve/defend/research/diplomacy agenda actions using abstract Freeciv state. It is not yet true UCT/MCTS. | Gives LLMs weak future-state attention pressure without mutating the live env. |
| `war_games_council` | Strategist, operations | Abstract counterfactual planner. | Scores expansion, defense, science, and diplomacy agendas using goals, threat, city count, and legal affordances. | Gives the leader a cheap agenda forecast without touching live env state. |
| `historian_archivist` | Strategist, science, operations | Doctrine and memory compressor. | Turns recent events, subagent reports, and audit/belief evidence into durable natural-language lessons. | Reduces small-LLM context overload and lets doctrine evolve over time. |
| `training_director` | Strategist, operations | Training priority planner. | Maps source counters and focused tensor coverage into dataset and promotion priorities. | Keeps low-level tensor improvement targeted rather than generic. |
| `defense_planner` | Strategist, diplomat, defense, foreign affairs | Defensive priority planner. | Converts front pressure into city production keywords and unit order intent. | Helps military and governor react to threat with scoped defensive pressure. |
| `diplomacy_review` | Diplomat, defense, foreign affairs | Treaty risk reviewer. | Classifies diplomatic action risk, relation grounding, veto/allow decisions, and review evidence. | Stops ungrounded concessions or reckless diplomatic moves. |
| `research_planner` | Strategist, science | Tech agenda planner. | Ranks tech intent from goals, threat, and legal tech samples. | Makes science choices reflect current empire needs. |
| `economy_planner` | Strategist, science, treasury | Budget posture planner. | Summarizes government, tax, science, luxury, and target rates. | Aligns treasury/economy behavior with doctrine. |
| `city_plan` | Coordinator, interior | Per-city production planner. | Creates city-local focus, build keywords, and reasons from goals, settlement, and defense reports. | Gives governor tensor policy a concrete but non-hardcoded city intent. |
| `interaction_budget` | Coordinator, treasury, operations | Reasoning budget planner. | Sets flags for LLM budget mode, whether diplomacy/defense is needed, and whether units should prefer tensor control. | Reduces compute and keeps LLM calls focused on high-value turns. |

## Communication And Ownership Contracts

| Contract | Meaning | Evidence surface |
|---|---|---|
| Advisors do not act | Advisor reports can change context and task pressure, but cannot emit env tuples. | `subagent_reports`, `advisor.*` metrics, no advisor `role_action.*` actions. |
| LLMs stay high-level except legal actor domains | `strategist` sets goals; `diplomat` and `science` may choose exact legal actions in their owned domains. | `source_action.llm`, role ownership checks, legal tuple trace. |
| Tensor roles are the hands | Unit/city/government low-level work should come from tensor policies where checkpoints exist. | `source_action.tensor_policy`, `tensor_agent_action.*`, task-board traces. |
| Utility is not a strategy | `utility` is only a legal fallback and should not dominate model-backed runs. | `source_action.utility`, `source_action.heuristic`, fallback counters. |
| Parent context is scoped | Each recipient gets only relevant environment facts, memories, manual notes, and tensor tasks. | `government_contexts`, `agent_state`, `agent_memory`, `tensor_task_board`. |
| Focused tensor attribution is mandatory for debugging | Broad roles choose actions, focused subexecutors identify which low-level skill was responsible. | `tensor_agent`, `tensor_agent_state`, `tensor_task_board` in action records. |
| Long-horizon commitments are explicit | Strategist plans persist through decaying doctrine entries and milestone checkpoints instead of being re-derived every turn. | `world_delta`, `doctrine_journal`, `plan_ledger`, `strategic_memory.*` metrics. |

## How To Read Impact In Traces

| Question | Trace fields or metrics to inspect |
|---|---|
| Did LLM reasoning run? | `swarm.agent.*`, `goal_source.llm`, `swarm_context`, public thought logs. |
| Did advisors influence the turn? | `subagent_reports`, `government.subdepartment.*`, `government_context`, `latent_requests`. |
| Did tensor agents execute actions? | `source_action.tensor_policy`, `tensor_agent_action.*`, action records with `tensor_agent`. |
| Did the fallback dominate? | `source_action.heuristic`, `source_action.utility`, `fallback.*`. |
| Did the government tree route correctly? | `government_plan.calls`, `government_context_keys`, handoff ledger. |
| Did the action stay legal? | `action.ctrl_type`, `action.actor_id`, `action.action_name`, `legal_actions`, smoke validator output. |
| Did gameplay improve? | City count, survival, population, tech count, score, idle rate, fallback rate, source distribution over repeated seeds. |

## Current Practical Gaps

| Gap | Why it matters | Next proof needed |
|---|---|---|
| Tensor policies are still young. | Legal tensor actions are not automatically strong gameplay. | Longer teacher traces reaching third-city timing, then BC/PPO promotion with live metrics. |
| LLM swarm is context-first, not full interactive ReAct. | Agents receive tools/subagent outputs before the LLM call rather than iteratively choosing tool calls. | Controlled ablation where different subagent/tool availability changes actual goal/action distributions. |
| Utility/heuristic fallback still exists. | It is needed for safety but can hide weak model control. | Model-only or prefer-model benchmarks with enforced fallback counters. |
| Society layer can add noise if unbounded. | Personality, ambition, and succession should affect routing, not break legality. | Counterfactual tests where government type/personality changes calls while action legality remains stable. |

## Engine-Grounded Agents Added From The Gap Analysis

The Freeciv engine boundary justified these additions because it already exposes
the state needed to make them useful. They now have runtime advisor
implementations and publish named reports/shared-state fields. They should be
kept only if traces show they change routing, tensor task-board entries, or
validation metrics.

| Agent | Type | Engine surface | Why it is justified | Output contract | Promotion proof |
|---|---|---|---|---|---|
| `cartographer_logistics` | Advisor | `map.status`, `map.terrain`, `map.extras`, `map.output`, `map.tile_owner`, `map.city_owner`, `map.unit_owner`, unit `x/y`, city `x/y`, legal unit movement/actions. | The engine exposes spatial topology, tile yields, ownership, known/seen status, and unit/city positions. Early expansion and worker quality depend on this, but current advisors mostly reason from counts. | Frontier tiles, safe settlement regions, road priorities, worker-target priorities, settler path risk, exploration gaps. | Engineer/governor tensor task board changes on the same legal surface; third-city timing or road/improvement quality improves over repeated seeds. |
| `territory_manager` | Advisor | Legal unit actions, city count, map visibility, route risk, city-health status. | Freeciv territory play is a repeated local allocation problem: settlers, workers, roads, scouting, and defense screens should not compete blindly for the same unit surface. | Territory posture and ordered work orders for settlement, roads, food, mines, scouting, and defensible routes. | Fixed legal-action counterfactuals change focused engineer task priorities without any advisor emitting actions. |
| `city_health_monitor` | Advisor | City size/population, food surplus-like fields, unhappy/angry/disorder-like fields, disease/pollution-like fields, legal city production options. | City production can regress if population, food, or unrest constraints are ignored; the governor needs these signals before picking production. | Health status, per-city risks, and option categories such as growth buffer, happiness, sanitation, or population-to-expansion. | City-health counterfactuals change governor task pressure and public-mood/escalation traces while legality remains stable. |
| `intelligence_director` | Advisor or LLM-lite advisor | `player.score`, `player.government`, `player.researching`, `player.love`, `player.embassy_txt`, `dipl.diplomatic_state`, diplomacy clauses, `others_unit`, `others_city`. | The engine already distinguishes hearsay versus embassy intelligence and tracks diplomacy state/contact. Current `threat_map` compresses too aggressively for multi-civ strategy. | Rival belief rows: expansion tempo, military risk, tech/economy clue, trust, uncertainty, likely next posture. | Diplomacy and defense choices change when embassy/diplomacy/player facts change; hostile concessions and undefended expansion decrease. |
| `verification_auditor` | Advisor/validator | Score logs via `EVALUATION_TAGS`, `mini_game_messages`, reward deltas, `get_game_results()`, action trace source counters. | The engine exposes cities, population, production, gold, tech, land area, units built/killed/lost/used, and minitask status. This is enough to detect whether plans actually improved gameplay. | Natural-language audit plus numeric deltas: city-count progress, idle/fallback rate, unit loss risk, tech progress, stalled objectives. | Failing traces produce latent requests; model promotion is blocked when fallback or growth metrics regress. |
| `mcts_rollout_planner` | Advisor/planner | Current city/unit counts, threat, legal settlement/worker/tech/diplomacy surfaces, goals, fronts. | The live env cannot be mutated inside the action loop, so long-horizon reasoning needs a cheap abstract forecaster that ranks agendas before tensor execution. | Bounded agenda forecasts, best first agenda, and best abstract line. | Forecast-best counterfactuals change task-board priorities and are later compared to extracted arena/live-seed outcomes before they are trusted more strongly. |
| `war_games_council` | Planner tool/advisor | Extracted arena envs, minitasks, score/eval tags, legal-action summaries, current goals/fronts. | The live engine is expensive, but the repo has extracted arenas and minitasks that can approximate agenda outcomes cheaply. This supports limited counterfactual planning without touching live env state. | 2-4 agenda forecasts such as expand/defend/tech/diplomacy with expected city, survival, tech, and risk deltas. | Government agenda changes under controlled counterfactuals and improves over 3+ seed benchmarks versus no-simulation baseline. |
| `historian_archivist` | Memory advisor | Blackboard memory, turn messages, public thought logs, score deltas, subagent reports, action outcomes. | The engine produces many low-level events; raw memory retrieval will overload small LLMs unless an agent compresses durable lessons and decays stale facts. | Natural-language doctrine, failure summaries, recurring bottlenecks, memory expiry/relevance scores. | Same LLM with archivist memory makes different and better long-horizon choices than without memory on repeated scenarios. |
| `training_director` | Offline system advisor | Teacher traces, BC/PPO reports, minitask results, arena results, fallback counters, focused tensor-agent metrics. | Focused tensor agents make it possible to identify exactly which low-level skill regressed. The training loop needs an agent that converts trace evidence into curriculum priorities. | Per-tensor-agent training queue, dataset gaps, promotion/rejection rationale. | Training jobs target the weakest executor and promotion criteria prevent model-backed regressions. |

Current validation order:

1. `cartographer_logistics` and `territory_manager`, because early-game growth still depends on concrete settler/worker/route surfaces.
2. `city_health_monitor`, because city growth and production can regress if food, population, or unrest pressure is invisible.
3. `intelligence_director`, because multi-civ runs need rival belief state beyond a single threat score.
4. `verification_auditor`, because it turns legal traces into outcome/source-regression evidence.
5. `mcts_rollout_planner` and `war_games_council`, because abstract counterfactual planning is useful only when input reports are clean.
6. `historian_archivist`, because small LLMs need compressed durable doctrine, not raw trace dumps.
7. `training_director`, because focused tensor agents need targeted data and promotion gates.

Agents not recommended yet:

| Candidate | Reason to defer |
|---|---|
| Culture/religion/propaganda departments | The current engine boundary does not expose enough concrete controllable surfaces for them to affect legal actions without becoming roleplay-only context. |
| Many more political offices | The society layer already has public mood, ambition, and succession. More offices should wait until counterfactual tests prove that identity dynamics improve routing rather than add noise. |
| Separate naval/air executors | Add only after live traces show naval/air legal surfaces appear often enough to train and validate. |

## Source Files

| Source file | Role |
|---|---|
| `src/civrealm/civ_team/architecture/agent_design.py` | Executable registry for all current agents and validation contracts. |
| `src/civrealm/civ_team/civ_team.py` | Env-facing control loop and role assembly. |
| `src/civrealm/civ_team/government/orchestrator.py` | Leader plan, cabinet calls, context publication, task-board publication. |
| `src/civrealm/civ_team/government/cabinet.py` | Cabinet department definitions. |
| `src/civrealm/civ_team/llm/swarm_runtime.py` | LLM swarm agent specs, tools, subagent calls, and handoff context. |
| `src/civrealm/civ_team/roles/advisors.py` | Advisor subagent implementations. |
| `src/civrealm/civ_team/roles/executors/focused.py` | Focused tensor executor identity and classifier logic. |
| `src/civrealm/civ_team/strategy/task_board.py` | Future-oriented task board for tensor agents. |
| `src/civrealm/civ_team/strategy/planning_memory.py` | World delta and decaying doctrine journal for LLM long-horizon memory. |
| `src/civrealm/civ_team/strategy/planning_ledger.py` | Milestone ledger and commitment revocation helpers. |
| `src/civrealm/civ_team/blackboard.py` | Shared state, memory, handoffs, action records, and trace evidence. |
| `src/civrealm/envs/freeciv_base_env.py` | Live Gymnasium boundary, score/evaluation access, and env reset/step contract. |
| `src/civrealm/freeciv/turn_manager.py` | Turn-local observation/action acquisition and tuple execution. |
| `src/civrealm/freeciv/map/map_state.py` | Map tensor fields: known/seen status, terrain, extras, output, ownership, city/unit occupancy. |
| `src/civrealm/freeciv/city/city_state.py` | City growth, production, happiness, improvements, and build availability fields. |
| `src/civrealm/freeciv/units/unit_state.py` | Unit position, health, moves, upkeep, type stats, and ownership fields. |
| `src/civrealm/freeciv/players/player_state.py` | Player score, government, research, tax/science/luxury, embassy, love, and opponent intelligence fields. |
| `src/civrealm/freeciv/players/diplomacy_state_ctrl.py` | Diplomacy state, treaty clauses, contact, meeting, and acceptance tracking. |
