# Government Runtime

This package gives CivTeam a legible government hierarchy.

The structure is:

```text
Leader / President
  -> cabinet department
    -> advisor subdepartment
      -> tensor executor role
        -> legal Freeciv action
```

The leader does not issue env actions. It writes a `government_plan` to the
blackboard, records why departments were called, and exposes a traceable routing
surface for LLM swarm prompts and tensor policies.

`context_splitter.py` adds the real-life information bottleneck: each called
subdepartment and executor receives a Pydantic-validated briefing folder instead
of the full game state. A settlement office sees city/unit affordances, expansion
pressure, and settlement memories; science sees tech affordances and research
cues; diplomacy sees relation/front cues. This keeps small LLMs from drowning in
irrelevant state and prevents tensor roles from being implicitly coupled through
accidental shared context.

`delegation.py` is the agent-local routing step. The leader/cabinet narrows the
agenda, but each active LLM agent decides from its own scoped briefing whether to
call a subagent or process the situation itself. This prevents the president from
becoming an omniscient dispatcher and makes tool/subagent use auditable per role.
By default this routing is rule-based. Set `CIVTEAM_LEARNED_DELEGATION=1` to
load `ckpts/civ_team/delegation_policy.json`, or set `CIVTEAM_DELEGATION_POLICY`
to an explicit checkpoint path. Missing checkpoints fall back visibly through
`delegation.policy_fallback.missing_learned` metrics instead of silently changing
behavior.

`review.py` is the upward escalation path. A subagent can submit a
`LatentRequest` when it sees a risk or strategic hint that should reach a parent
department. The active political structure then decides whether reviewer output
is only advice, an escalation, or a veto. This is how diplomacy safety and
mechanics hints stay as auditable subagent outputs instead of hidden role-code
constants.

Design anchors:

- [Feudal Reinforcement Learning](https://www.gatsby.ucl.ac.uk/~dayan/papers/dh93.html):
  high-level managers set tasks for lower-level managers/workers. CivTeam maps
  this to leader -> cabinet -> subdepartment -> executor.
- [Options / temporal abstraction](https://www.ece.uvic.ca/~bctill/papers/learning/Sutton_etal_1999.pdf):
  higher layers select temporally extended intent while executors still choose
  primitive legal actions.
- [Generative Agents](https://arxiv.org/abs/2304.03442):
  believable institutions need explicit observation, planning, memory, and
  reflection rather than stateless prompting.
- [Theory of Mind for Multi-Agent Collaboration](https://arxiv.org/abs/2310.10701):
  explicit belief/state representations reduce hallucination and long-context
  failure in collaborative LLM agents.

Operational rule:

```text
raw Freeciv state -> environment frame -> government plan -> scoped context slice
                  -> agent delegation decision -> subagent or self-processing
                  -> optional latent request / review decision
                  -> legal proposal/action
```

No subdepartment should require raw observation access for normal operation. If a
new role needs more state, add it to the context splitter's jurisdictional map
and cover it with a test. If a new LLM role needs a helper, add the helper to the
role's swarm spec and make the role's delegation rule prove when it is called.

## Subfolder Map

- `cabinet/`: department and leader-to-cabinet responsibilities.
- `context/`: scoped briefing folders and state splitting.
- `delegation_rules/`: per-agent subagent call decisions.
- `authority/`: political structure, review, and veto semantics.
- `society/`: office holders, public mood, ambition, and succession interface.
