# CivTeam Engine Wiring Audit

This audit answers whether the new government/advisor agents are connected to
the Freeciv decision surface or merely producing semantic reports.

## Current Wiring Evidence

| Area | Engine grounding | Runtime evidence |
|---|---|---|
| Current-turn advisor timing | The coordinator now refreshes the government plan after non-acting advisors publish reports and before env-facing roles propose actions. | `government.plan.refreshed_after_advisors` metric; `tensor_task_board` contains current-turn advisor evidence. |
| Legal action boundary | Acting roles still emit only `(ctrl_type, actor_id, action_name)` selected from `info["available_actions"]`. | `record_interaction()` stores `legal_actions`, `action_tuple`, ownership, source, and focused tensor agent. |
| Logistics grounding | `cartographer_logistics` reads map status, city count, legal unit actions, and threat state. | Writes `logistics_plan`; task board uses `logistics_priority` to adjust settlement, worker, and recon tasks. |
| Rival belief grounding | `intelligence_director` reads `others_player`, `others_unit`, `others_city`, diplomacy/foreign relation state, visible score/government/research/love, and embassy-like facts. | Writes `opponent_beliefs`; task board and diplomat metadata use rival threat/trust/posture evidence. |
| Diplomatic review | `diplomat` requests `intelligence_director` if beliefs are absent, then routes LLM diplomatic picks through `diplomacy_review`. | Review evidence includes relation facts and opponent belief for the selected target. |
| Tensor bridge | Tensor policies receive a bridge digest that includes goals, fronts, city plans, strategic flags, logistics, opponent beliefs, audits, forecasts, doctrine, training priorities, and task-board rows. | `tensor_bridge` memory entries and action trace `actor_context`/`tensor_agent_state`. |
| Trace proof surface | Action traces now include `logistics_plan`, `opponent_beliefs`, `verification_audit`, `wargame_forecasts`, `historical_doctrine`, and `training_priorities`. | Smoke validators and downstream audits can prove whether a selected action had grounded inputs. |

## Tests Run

```text
python -m pytest -q -o addopts='' tests/civ_team
271 passed
```

New targeted proof:

```text
tests/civ_team/test_engine_grounded_agent_wiring.py
```

This test creates a Freeciv-shaped decision surface with city production,
visible rival entities, map status, and legal actions. It proves:

- Advisor reports are created in the same turn.
- The government plan is refreshed after advisor publication.
- The tensor task board contains advisor-derived evidence.
- The final action trace carries logistics, opponent-belief, and verification
  audit fields.

## Remaining Gaps

| Gap | Why it matters | Next proof |
|---|---|---|
| No live Docker rerun after this wiring change. | Unit/extracted tests prove contracts, not live server behavior. | Run 4-civ Docker `government_hybrid` with trace validation and inspect source/fallback/city metrics. |
| Map logistics are shallow. | `cartographer_logistics` currently uses visibility and action affordances, not terrain yields, path distance, or road-network quality. | Add extracted map-slice tests where different terrain/yield/path surfaces change task priorities. |
| Opponent beliefs are heuristic estimates. | CICERO-style belief state should learn from commitments, violations, and historical outcomes. | Add commitment ledger plus counterfactual tests where broken agreements reduce trust and alter diplomacy. |
| War-games are abstract scores, not rollouts. | Forecasts can influence agenda, but they are not predictive simulations yet. | Connect `war_games_council` to extracted arenas/minitasks and compare forecasted vs realized deltas. |
| Tensor policies may ignore new context. | The bridge passes grounded fields, but learned policies must be trained to use them. | Retrain BC/PPO on traces containing advisor evidence and run ablations with/without each field. |
| Verification audit has limited outcome data during pre-action turns. | It sees source/action history immediately, but real growth/score deltas depend on post-step rewards/results. | Feed score/city/population deltas into `observe_reward()` or live benchmark summaries. |
| Diplomacy is still legal-action selection, not full negotiation contracts. | Freeciv treaty clauses are grounded, but there is no multi-turn agreement/sanction protocol yet. | Add treaty-intent memory and sanction tests for promise/violation cycles. |
| Planner timing is improved but not perfect. | Current-turn advisors now affect tensor task boards, but LLM strategist replan cadence can still lag fast-changing state. | Add event-triggered strategist replans for high-threat, new-contact, and settlement-window events. |

## Practical Next Step

Run a short live benchmark after this patch:

```text
.\.venv\Scripts\python.exe -m civrealm.civ_team.validation.live_multiciv --mode government_hybrid --max-steps 30 --civs 4 --trace-out traces/runs/live_multiciv/government_hybrid_engine_grounded_30step.jsonl --out traces/runs/live_multiciv/government_hybrid_engine_grounded_30step.json
```

Acceptance criteria:

- No illegal actions.
- `government.plan.refreshed_after_advisors > 0`.
- Trace rows contain non-empty `logistics_plan`, `opponent_beliefs`, and
  `verification_audit`.
- Model-backed modes do not silently fall back to heuristic on complex actions.
- City count, units, survival, source distribution, and fallback rate are
  recorded for promotion/rejection decisions.
