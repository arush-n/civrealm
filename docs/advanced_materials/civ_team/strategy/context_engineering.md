# CivTeam Context Engineering

## Purpose

CivRealm/Freeciv exposes older structured state surfaces: nested observations,
legal-action maps, role reports, and trace dictionaries. Small LLMs can read
those dictionaries, but they parse them inconsistently when the context becomes
large. CivTeam now compiles that state into stable semantic topic tokens before
prompting.

The goal is not to hide data. The goal is to make each prompt read like a
briefing packet:

```text
topic -> why it matters -> bounded evidence -> legal action surface
```

## Research Grounding

- [HiAgent](https://aclanthology.org/2025.acl-long.1575/) argues that
  long-horizon agents should chunk working memory by subgoals instead of
  replaying entire action-observation histories.
- [ACON](https://arxiv.org/abs/2510.00615) frames context compression as
  optimizing observations and histories into concise condensations that preserve
  task performance, especially for smaller agents.
- [From language to action](https://link.springer.com/article/10.1007/s10462-025-11471-9)
  emphasizes coordinated memory, specialized domain reasoning, structured
  prompting, and memory as the difference between reactive tools and coherent
  agents.
- [Structured Outputs in Prompt Engineering](https://aclanthology.org/2025.wasp-main.13.pdf)
  supports structured formats such as JSON, XML, and phased structures for
  verifiability, consistency, and reduced hallucination.
- [Brain-inspired agentic architecture](https://www.nature.com/articles/s41467-025-63804-5)
  reports that multi-agent planning benefits from specialized roles, not merely
  multiple generic LLM instances.

## Topic Token Contract

Runtime renderer:

```text
src/civrealm/civ_team/llm/context_tokens.py
```

Prompt shape:

```xml
<civ_context version="topic_tokens.v1">
<topic id="legal_affordances" priority="3" source="government_context">
title: Legal action surface
- ctrl_types=['city', 'unit']
- actor_counts={'city': 1, 'unit': 1}
</topic>
</civ_context>
```

High-priority topics:

- `decision_brief`: the exact question, authority, and binding constraints for
  the active LLM role.
- `role_identity`: agent office, persona, jurisdiction.
- `government_scope`: leader agenda, departments, doctrine, goal slice.
- `legal_affordances`: exact Freeciv control surfaces and sampled legal actions.
- `manual_grounding`: role-specific Freeciv manual rules.
- `subagent_map`: parent agent knowledge of one-layer child agents.
- `working_memory`: agent-local state and memory references.
- `tool_outputs`: read-only tools available to the LLM.

## Runtime Rules

- LLM prompts receive topic tokens before legacy dictionary renderings.
- Government context slices include `manual_briefing`, so tensor-facing and
  LLM-facing context agree on Freeciv mechanics.
- Parent LLM agents receive only one layer of subagent descriptions. Deeper
  hierarchy must be reached by delegation, not by dumping every agent into one
  context.
- Legal action masks remain the final authority. Topic tokens can guide
  decisions but cannot authorize an illegal Freeciv tuple.

## Cleanup Policy

Trace files are now treated as active evidence, not permanent scratch space.

- Keep files referenced by tests, docs, runbooks, or currently inspected public
  thought logs.
- Archive unreferenced `.log` files and superseded exploratory traces under
  `traces/archive/<date>_<reason>/`.
- Write a manifest for every archive move so evidence can be restored.
- Do not move canonical fixtures such as `env_boundary_probe_hybrid_5t.jsonl`,
  `deep_e2e_heuristic_12t.jsonl`, or
  `docker_4civ_government_hybrid_10t_actions.jsonl`.

Current cleanup manifest:

```text
traces/archive/2026-04-27_context_modernization/manifest.json
traces/archive/2026-04-27_deep_trace_prune/manifest.json
```

## Flaw Audit

Runtime audit:

```text
python -m civrealm.civ_team.validation.system_flaw_audit \
  --trace traces/runs/government_hybrid/public_thought_context_topics_3step.jsonl \
  --trace traces/runs/government_hybrid/public_thought_context_topics_actions_3step.jsonl \
  --out traces/diagnostics/system_flaw_audit_context_topics_3step.json
```

The audit checks:

- Required topic tokens render before prompt truncation.
- Public thought traces include goal-grounding evidence.
- Selected-action source distribution is not dominated by heuristic/utility
  fallback.
- Model traces contain tensor actions when model-backed execution is expected.

Current known flaw status:

- Historical public-thought traces such as `public_thought_4civ_3t.jsonl` and
  `public_thought_4civ_8step.jsonl` predate `goal_grounding_delta`; keep them
  only as historical evidence.
- Fresh context-token trace `public_thought_context_topics_3step.jsonl` passes
  the flaw audit with tensor and LLM actions present.
