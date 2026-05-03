# CivTeam Handoff System

## Why Handoffs Exist

The blackboard answers "what is shared?" The handoff ledger answers "who has
responsibility now?"

That distinction matters. A city-plan advisor can publish facts to the shared
state, but the governor should only act after there is a directed transfer:

```text
city_plan -> governor:
  purpose = assign production focus
  report = {city_id: focus, reason, keywords}
```

Likewise, a role proposal is not an env action until the arbiter accepts
responsibility and hands the final tuple to the env:

```text
role -> arbiter -> env
```

## Research Grounding

Handoffs combine four ideas from older, useful research traditions:

- Blackboard systems: specialists contribute partial solutions into a common
  workspace, but a control component decides what knowledge source acts next.
- Contract Net Protocol: task allocation is a directed contract between manager
  and contractor, not vague shared state.
- SharedPlans: collaborative agents need explicit commitments about who is
  responsible for a subtask and what information is mutually believed.
- Options/HRL: high-level choices hand control to lower-level policies under
  initiation/termination conditions.

Sources:

- https://www.sciencedirect.com/science/article/abs/pii/0004370285900633
- https://ieeexplore.ieee.org/document/4308546
- https://www.sciencedirect.com/science/article/abs/pii/S0004370296000369
- https://www.ece.uvic.ca/~bctill/papers/learning/Sutton_etal_1999.pdf

## Formal Model

Let the common state be `C_t`. A handoff packet is:

```text
h_t = (sender, recipient, kind, payload, reason, provenance, accepted)
```

The contract table defines allowed edges:

```text
K(kind) = (allowed_senders, allowed_recipients, required_payload_keys)
```

A packet is valid iff:

```text
sender in allowed_senders(kind)
recipient in allowed_recipients(kind)
required_payload_keys(kind) subset payload.keys()
```

Invalid handoffs are not silent. They are rejected into the ledger:

```text
H_t.accept(h) = false -> h in rejections
```

## Current Directed Edges

`env -> coordinator`

Transfers the current observation and legal-action decision surface.

`strategist -> coordinator`

Transfers the current civilization command/goal vector.

`advisor -> caller`

Transfers compressed specialist reports. Advisors do not own env actions.

`acting_role -> arbiter`

Transfers one proposed env-facing action plus score/source/reason.

`arbiter -> env`

Transfers the final selected `(ctrl_type, actor_id, action_name)` and the legal
action set it was selected from.

## Design Invariants

1. No ghost authority.

Only the strategist may hand off `goal`. A governor attempting
`governor -> coordinator: goal` is rejected.

2. No ungrounded action boundary.

The final env handoff must include both `action_tuple` and `legal_actions`.

3. Advisors cannot secretly act.

Advisor handoffs are `advisor_report`, not `proposal` or `action`.

4. Every selected action has a chain.

For a valid action trace, we should be able to reconstruct:

```text
strategist -> role: goal
advisor -> role: advisor_report
role -> arbiter: proposal
arbiter -> env: action
```

5. Handoff is auditable training data.

Every packet has provenance and a stable packet id. Later we can train:

```text
P(success | sender, recipient, kind, payload_features)
```

to learn which handoffs are actually useful.

## Practical Meaning

This turns "agents interact" from a vibe into a checkable chain of custody. If a
bad action happens, we can ask:

- Did the env hand off the legal actions?
- Did the strategist hand off the right goal?
- Did advisors hand off relevant compressed state?
- Did the acting role hand off a proposal to the arbiter?
- Did the arbiter hand off a legal final action?

If any answer is "no," that is an architecture bug rather than a training
problem.
