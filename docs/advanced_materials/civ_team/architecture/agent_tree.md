# CivTeam Agent Tree

This is the parent/child view of the current multiagent government. The
executable registry is `src/civrealm/civ_team/architecture/agent_design.py`;
this file is the readable map for routing and ownership.

## Design Anchor

CICERO is the relevant diplomatic precedent: it combined strategic reasoning,
opponent belief/intent inference, and controllable language for Diplomacy
rather than treating negotiation as generic chat. CivTeam adopts the same
separation of concerns:

- `intelligence_director` models rival belief, intent, trust, and uncertainty.
- `diplomacy_review` verifies whether proposed treaty/player actions are
  grounded in relation facts and authority policy.
- `diplomat` chooses only exact legal `dipl`/`player` actions.
- `verification_auditor` checks that diplomacy and broader planning affect real
  trace outcomes instead of just producing plausible text.

Related references:

- CICERO / Diplomacy strategic reasoning plus dialogue:
  https://pubmed.ncbi.nlm.nih.gov/36413172/
- Negotiation, contracts, broken commitments, and sanctioning in Diplomacy:
  https://www.nature.com/articles/s41467-022-34473-5
- AgentBench-style interactive validation standard:
  https://arxiv.org/abs/2308.03688

## Top-Level Runtime Tree

```text
Freeciv env
  -> CivTeam.act()
      -> government_leader
          -> interior_department
          -> defense_department
          -> science_department
          -> treasury_department
          -> foreign_affairs_department
          -> operations_department
      -> coordinator
          -> LLM roles
          -> advisor subagents
          -> tensor executor roles
          -> utility fallback
      -> arbiter
          -> one legal Freeciv tuple: (ctrl_type, actor_id, action_name)
```

## Government Tree

```text
government_leader
  -> interior_department
       -> settlement_planner
       -> cartographer_logistics
       -> territory_manager
       -> city_health_monitor
       -> mechanics_tutor
       -> strategy_tutor
       -> public_mood
       -> city_plan
       -> engineer
       -> governor

  -> defense_department
       -> threat_map
       -> intelligence_director
       -> defense_planner
       -> diplomacy_review
       -> military
       -> governor
       -> economy

  -> science_department
       -> research_planner
       -> strategy_tutor
       -> historian_archivist
       -> science
       -> governor

  -> treasury_department
       -> economy_planner
       -> public_mood
       -> interaction_budget
       -> verification_auditor
       -> economy
       -> governor

  -> foreign_affairs_department
       -> threat_map
       -> intelligence_director
       -> diplomacy_review
       -> defense_planner
       -> diplomat
       -> military

  -> operations_department
       -> interaction_budget
       -> ambition_broker
       -> succession_council
       -> verification_auditor
       -> mcts_rollout_planner
       -> war_games_council
       -> historian_archivist
       -> training_director
```

## LLM Swarm Tree

```text
strategist
  -> settlement_planner
  -> cartographer_logistics
  -> territory_manager
  -> city_health_monitor
  -> mechanics_tutor
  -> strategy_tutor
  -> public_mood
  -> ambition_broker
  -> succession_council
  -> intelligence_director
  -> verification_auditor
  -> mcts_rollout_planner
  -> war_games_council
  -> historian_archivist
  -> training_director
  -> defense_planner
  -> research_planner
  -> economy_planner
  -> handoff: diplomat
  -> handoff: science

diplomat
  -> intelligence_director
  -> diplomacy_review
  -> defense_planner
  -> public_mood
  -> verification_auditor
  -> handoff: strategist

science
  -> research_planner
  -> economy_planner
  -> strategy_tutor
  -> historian_archivist
  -> handoff: strategist
```

## Tensor Executor Tree

```text
engineer
  -> settlement_executor
  -> worker_infrastructure_executor
  -> recon_executor

governor
  -> city_growth_executor
  -> city_defense_executor
  -> city_economy_executor

military
  -> field_defense_executor

economy
  -> macro-rate / government-control executor path
```

Focused tensor executors are ownership and training identities. The broad role
still emits the env tuple; the focused executor tag explains which low-level
skill owned the decision for training and debugging.

## Diplomatic Head Contract

```text
observation + info + blackboard
  -> intelligence_director:
       opponent_beliefs = {
         player_id,
         stance,
         trust,
         threat,
         visible_units,
         visible_cities,
         belief_posture,
         uncertainty
       }
  -> diplomat:
       choose exact legal dipl/player action
  -> diplomacy_review:
       allow / warn / veto based on relation grounding
  -> verification_auditor:
       check source mix, fallback rate, and outcome deltas
```

This keeps negotiation grounded in Freeciv state. Natural language can describe
why a deal makes sense, but the game-facing output must still be a legal action
from the current environment surface.

## Purpose Check

Every child must satisfy at least one of these tests:

- It writes a named shared-state field used by parents, prompts, task boards, or
  traces.
- It changes routing or selected subagents under a controlled counterfactual.
- It changes tensor task pressure without emitting env actions.
- It blocks or warns about a bad action through review/audit logic.
- It identifies a training gap tied to a focused tensor executor.

Agents that do not satisfy one of those tests should be removed or merged.
