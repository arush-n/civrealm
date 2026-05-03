# Escalation And Review Framework

The government layer now treats safety, hints, and vetoes as subagent outputs,
not as hidden role-code constants.

## Runtime Contract

1. A subagent observes scoped state and emits an `advisor.report`.
2. If the report is important but not directly executable, it submits a
   `LatentRequest`.
3. The government leader reads recent open requests during the next plan and
   can route extra departments or subdepartments.
4. A reviewer can produce a `ReviewDecision`; the active political structure
   decides whether that decision is `allow`, `warn`, `escalate`, or `veto`.
5. Env-facing roles still emit only legal Freeciv tuples.

This gives us a "webhook-like" upward path:

```text
subagent -> latent request -> parent department -> government leader
         -> scoped context update -> role/tensor/LLM action proposal
```

## Political Authority

Different structures resolve review pressure differently:

- `frontier_cabinet`: accepts more risk for expansion; only severe issues veto.
- `security_council`: defense reviewers have low-threshold veto authority.
- `foreign_ministry`: diplomacy reviewers can veto unsafe concessions.
- `technocratic_cabinet`: expert warnings usually shape context before vetoing.
- `cabinet_directive`: default mixed-advice routing.

## Gameplay Hints vs Fine-Tuning

Use a mechanics hint advisor first. It is cheap, inspectable, and can be
ablated. Fine-tuning should come later, after traces show which hints reliably
improve long-horizon outcomes such as city count, survival, tech progress, and
score. The hint advisor must not choose env actions; it only changes context and
requests.

## Research Anchors

- FeUdal/options: managers emit abstract goals; workers execute local policies.
- SayCan: language intent is grounded through affordances and reviewer scores.
- ReAct/tool use: agents should request missing expertise instead of assuming.
- CICERO/repeated games: diplomacy needs strategic review, not only legal text.
