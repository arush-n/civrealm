# CivTeam Agentic Framework Review

This review answers one narrow question: should CivTeam adopt a general
agentic framework for the tensor-agent / LLM-agent interaction layer?

## Recommendation

Keep the per-step game controller framework-free for now. CivTeam should keep
using typed local contracts:

```text
RoleContext -> ActionDecision -> Proposal -> Arbiter -> env action tuple
```

Use agentic frameworks only around the controller, not inside it:

- Benchmark orchestration.
- Trace review and summarization.
- Human-in-the-loop experiment dashboards.
- Offline replay analysis.
- Research automation over saved JSONL traces.

This gives us the useful parts of agentic systems without putting a
conversation runtime between Freeciv and the single legal action tuple.

## Framework Findings

LangGraph

- Useful mental model: agents as graph nodes, state as shared graph state, and
  routing as edges.
- This matches our existing coordinator/arbiter structure, but CivTeam already
  has a smaller deterministic graph.
- Best use here: offline trace analysis workflows or benchmark pipelines.
- Source: <https://www.langchain.com/blog/langgraph-multi-agent-workflows>

Microsoft Agent Framework / AutoGen lineage

- Useful for explicit workflows, middleware, telemetry, and long-running
  human-in-the-loop processes.
- Their own docs recommend using a normal function when a task is well-defined.
  A CivTeam step is exactly that: gather proposals, arbitrate, emit one legal
  tuple.
- Best use here: experiment orchestration and eval dashboards, not per-step
  control.
- Source: <https://learn.microsoft.com/en-us/agent-framework/overview/>

CrewAI

- Useful split between Flows, which control execution, and Crews, which group
  autonomous agents.
- For CivTeam, this is too high-level for the inner loop but reasonable for
  outer-loop research automation.
- Best use here: coordinating report generation from benchmark artifacts.
- Source: <https://docs.crewai.com/en/introduction>

Swarm-style handoffs

- Useful primitive: lightweight agents plus handoffs.
- It is explicitly stateless between calls, which is attractive for tests, but
  CivTeam already has typed handoffs through `Proposal.extra["source"]`,
  `TeamBlackboard`, and the arbiter.
- Best use here: a reference design pattern, not a dependency.
- Source: <https://github.com/openai/swarm>

## Paper Guidance For Games

AlphaStar and OpenAI Five show that strong game agents come from stable,
scalable training loops, self-play/league diversity, and high-throughput
rollouts, not from chat-style orchestration.

- AlphaStar used a league of continually adapting strategies and
  counter-strategies for StarCraft II.
- OpenAI Five scaled self-play on a long-horizon, imperfect-information team
  game.
- Sources:
  <https://www.nature.com/articles/s41586-019-1724-z>,
  <https://openai.com/index/dota-2-with-large-scale-deep-reinforcement-learning/>

QMIX and MADDPG support the same core lesson for CivTeam: centralized training
can use global state, but execution should remain decentralized, compact, and
explicit.

- QMIX: centralized training with decentralized execution through value
  factorization.
- MADDPG: centralized critics help stabilize learning in multi-agent settings.
- Sources:
  <https://arxiv.org/abs/1803.11485>,
  <https://papers.neurips.cc/paper/7217-multi-agent-actor-critic-for-mixed-cooperative-competitive-environments>

## Paper Guidance For LLM-To-Tensor Interaction

SayCan is the closest fit for CivTeam's desired intersection: the LLM supplies
semantic intent, while policy/value estimates ground choices in what the
environment can actually do.

```text
score(a) = alpha * language_intent(a)
         + beta  * tensor_affordance(a)
         + gamma * safety(a)
```

CivTeam's current v1 does not fuse scores yet. It validates the plumbing:

```text
LLM strategist -> GoalVector
Tensor role    -> legal action score
Arbiter        -> one env tuple
Trace          -> proof of source and legality
```

LLaRP suggests a later direction: train language-conditioned policies directly
through environment interaction. That is a training project, not a framework
adoption requirement.

- Sources:
  <https://arxiv.org/abs/2204.01691>,
  <https://arxiv.org/abs/2310.17722>

## Engineering Decision

For now:

- Do not add LangGraph, AutoGen, CrewAI, or Swarm to the inner game loop.
- Keep LLM calls isolated to strategist/diplomat/science/critic adapters.
- Keep tensor policies isolated behind `act_unit` and `act_city`.
- Keep the arbiter as the only final action emitter.
- Add framework integrations only as optional offline tools over traces.

Low-compute regression check:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -o addopts= tests\civ_team\test_framework_boundaries.py
```
