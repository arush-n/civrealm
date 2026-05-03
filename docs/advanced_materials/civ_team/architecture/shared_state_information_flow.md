# CivTeam Shared-State Information Flow

## Thesis

CivTeam should not be a pile of independent agents that happen to act in the
same process. It should behave like a decentralized organization with a common
operating picture:

```text
env observation -> shared information state C_t
agent local role state z_t^r = read_r(C_t)
agent message/proposal m_t^r = write_r(z_t^r)
arbiter action a_t = select(C_t, {m_t^r})
```

The implementation now has two layers:

- `TeamBlackboard`: durable shared state and memory.
- `InformationFlowBus`: typed, auditable messages proving how state moved from
  env to agents and from agents to each other.

## Research Grounding

- Blackboard control architectures were designed for multiple specialist
  modules sharing facts, partial solutions, and control decisions through a
  common workspace. Hayes-Roth's blackboard architecture framed this as a
  control problem: which knowledge source should act at each point?
- Common-information control formalizes decentralized decision-making when
  controllers share part of their observation/action histories. It shows the
  decentralized problem can be transformed into a coordinator problem over
  common information.
- Centralized-training/decentralized-execution multi-agent RL uses shared state
  during training/evaluation to stabilize learning while role policies remain
  local at execution time.
- ReAct-style observe-think-act loops justify treating environment interaction
  as grounded tool use, not ungrounded text generation.

Sources:

- https://www.sciencedirect.com/science/article/abs/pii/0004370285900633
- https://arxiv.org/abs/1209.1695
- https://arxiv.org/abs/1706.02275
- https://arxiv.org/abs/2210.03629

## Formal Contract

Let `C_t` be the common shared state:

```text
C_t = {
  env.state,
  env.legal_actions,
  brain.goal,
  advisor.report,
  memory.event,
  safety.grounding
}
```

Each role `r` has a read map and write map:

```text
read_r: C_t -> z_t^r
write_r: z_t^r -> M_t^r
```

The action roles write proposals:

```text
M_t^r contains p_t^r = (role, ctrl_type, actor_id, action_name, score, source)
```

The arbiter selects:

```text
a_t = argmax_{p in union_r M_t^r} utility(p, C_t)
```

The env-facing invariant remains:

```text
a_t in A_t = {(ctrl_type, actor_id, action_name)}
```

## Practical Invariants

1. Environment facts are shared.

```text
env can write env.state and env.legal_actions.
all roles can read them.
```

2. The strategist owns goals.

```text
only strategist can write brain.goal.
all executor roles can read it.
```

3. Advisors do not act directly.

```text
advisors write advisor.report.
acting roles consume those reports.
```

4. Tensor roles expose their conditioning.

```text
tensor-controlled roles write tensor.context with goal/front/city-plan inputs.
```

5. Proposals are routed through arbitration.

```text
acting roles write role.proposal.
arbiter reads role.proposal and writes/records safety.grounding.
```

6. Memory is shared but namespaced.

```text
agents may write durable memory.event, but namespace ownership prevents
silent overwrite.
```

## Proof Sketches

Shared-state sufficiency:

If every acting role's local decision is a function of `C_t` plus its role-local
policy parameters, then two agents reading the same `C_t` cannot disagree about
public facts such as goals, legal actions, foreign relations, or advisor
reports. They may choose different actions because their policies differ, but
the disagreement is intentional specialization rather than state divergence.

Non-overwrite:

For every channel `c`, `InformationFlowBus.can_write(role, c)` is checked before
publication. Therefore, a non-owner write either appears in `rejections` or does
not enter the live signal set. This makes accidental role overwrite observable
and testable.

Grounded interaction:

Every env-facing trace record reconstructs `env.legal_actions`, `brain.goal`,
`role.proposal`, and, when applicable, `tensor.context`. Therefore the trace can
be audited after the fact for the path:

```text
env affordance -> role proposal -> arbiter choice -> env action
```

If the path is missing, the trace fails the information-flow summary.

## Implementation Surface

- `src/civrealm/civ_team/architecture/information_flow.py`
- `TeamBlackboard.information_bus`
- `TeamBlackboard.publish_signal(...)`
- `TeamBlackboard.read_signals(...)`
- `TeamBlackboard.information_flow_snapshot(...)`
- `CivTeam.snapshot()["information_flow"]`

The goal is not more bureaucracy. It is a compact proof surface: when a run
looks good, we can verify that it looked good because the agents shared the same
state and handed information through the intended channels.
