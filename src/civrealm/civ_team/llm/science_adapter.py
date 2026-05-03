"""Ollama Science Advisor: ranks tech_focus given the current situation."""
from __future__ import annotations

import os
from typing import List, Optional

from civrealm.civ_team.llm.budget import (
    LLMCallBudget,
    LLMBudgetConfig,
    LLMCallSkipped,
    mark_call,
    mark_skip,
    turn_from_context,
)
from civrealm.civ_team.llm.cache import LRUCache
from civrealm.civ_team.llm.action_repair import local_legal_action_repair
from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig
from civrealm.civ_team.llm.runtime import build_adapter_runtime
from civrealm.civ_team.llm.swarm_runtime import (
    build_swarm_context,
    render_swarm_context,
)
from civrealm.civ_team.llm.schemas import TechChoiceResponse, schema_text
from civrealm.civ_team.llm.context_payload import (
    llm_agent_payload,
    render_llm_agent_payload,
)


SYSTEM_PROMPT = (
    "You are the Science Advisor in Freeciv. "
    "Given legal tech choices, pick ONE to research next. "
    "Use decision_context to align the tech with the current horizon and tensor "
    "executor needs. "
    "If uncertain, choose the first legal candidate exactly rather than inventing "
    "a new tech name. "
    'Respond as JSON: {"tech": "<exact legal name>", "reason": "<short>"}\n'
    f"Pydantic JSON schema: {schema_text(TechChoiceResponse)}"
)


class OllamaScienceAdvisor:
    def __init__(self, client: Optional[OllamaClient] = None,
                 config: Optional[OllamaConfig] = None,
                 cache_size: int = 128,
                 budget: Optional[LLMCallBudget] = None,
                 budget_config: Optional[LLMBudgetConfig] = None):
        self.cache = LRUCache(capacity=cache_size)
        self.budget_config = budget_config or (
            budget.config if budget is not None else LLMBudgetConfig()
        )
        self.turn_cache_enabled = _env_bool("CIVTEAM_SCIENCE_TURN_CACHE", False)
        runtime = build_adapter_runtime(
            "science",
            client=client,
            config=config,
            budget=budget,
            budget_config=self.budget_config,
            temperature=0.1,
            num_ctx=2048,
            timeout=20.0,
        )
        self.budget_config = runtime.budget_config
        self.budget = runtime.budget
        self.client = runtime.client

    def choose_tech(self, ctx, legal: List[str]) -> Optional[str]:
        goals = ctx.blackboard.goals
        use_cache = self.turn_cache_enabled or not self.budget_config.force_every_step
        key = _science_cache_key(ctx, legal, same_turn=self.turn_cache_enabled)
        if use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                ctx.blackboard.bump("llm.cache_hit.science")
                return hit if hit in legal else None
        legal_candidates = _candidate_tech_actions(
            legal,
            goals.tech_focus,
            self.budget_config.max_legal_actions_for_llm,
        )
        if len(legal_candidates) < len(legal):
            ctx.blackboard.bump("llm.legal_subset.science")
        allowed, reason = self.budget.try_acquire(
            "science", turn_from_context(ctx)
        )
        if not allowed:
            mark_skip(ctx, "science", reason)
            raise LLMCallSkipped("science", reason)
        mark_call(ctx, "science")
        swarm_context = build_swarm_context(ctx, "science")
        swarm_text = render_swarm_context(swarm_context)
        agent_payload = render_llm_agent_payload(llm_agent_payload(ctx, "science"))
        user = (
            f"Strategist weights: expansion={goals.expansion_weight:.2f} "
            f"military={goals.military_weight:.2f} tech={goals.tech_weight:.2f} "
            f"diplomacy={goals.diplomacy_weight:.2f}\n"
            f"Strategist tech_focus (preferred order): {goals.tech_focus}\n"
            f"Legal candidates: {legal_candidates}\n"
            f"Candidate count: {len(legal_candidates)} of {len(legal)} legal actions\n"
            f"{agent_payload}\n\n"
            f"{swarm_text}\n\n"
            "Pick one. Return JSON {tech, reason}."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        matched, parsed, repaired = _chat_and_match_tech_response(self.client, messages, legal)
        if matched is not None:
            if repaired:
                ctx.blackboard.bump("llm.repair.local.science")
            ctx.blackboard.record_llm_output(
                "science",
                f"{parsed.reason} -> {matched}",
                payload={"tech": parsed.tech, "matched_action": matched, "reason": parsed.reason},
            )
            if use_cache:
                self.cache.put(key, matched)
            return matched

        ctx.blackboard.bump("llm.retry.science")
        mark_call(ctx, "science")
        repair_user = (
            "Your previous response was not a valid legal tech action. "
            "Return only JSON with tech set to one exact item from this list: "
            f"{legal_candidates}\n"
            f"If uncertain, choose this exact action: {legal_candidates[0] if legal_candidates else legal[0]}\n"
            'Example: {"tech": "research tech Pottery 63", "reason": "early growth"}'
        )
        matched, parsed, repaired = _chat_and_match_tech_response(
            self.client,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": repair_user},
            ],
            legal,
            temperature=0.0,
        )
        if matched is not None:
            if repaired:
                ctx.blackboard.bump("llm.repair.local.science")
            ctx.blackboard.record_llm_output(
                "science",
                f"{parsed.reason} -> {matched}",
                payload={"tech": parsed.tech, "matched_action": matched, "reason": parsed.reason},
            )
            if use_cache:
                self.cache.put(key, matched)
            return matched
        return None


def _candidate_tech_actions(legal: List[str],
                            tech_focus: List[str],
                            limit: int) -> List[str]:
    """Rank a large Freeciv tech action set into a prompt-sized legal subset."""
    limit = max(1, int(limit or 1))
    # Freeciv exposes both immediate research changes and long-horizon tech
    # goals. In the live loop this role owns the immediate action surface, so
    # do not let a small model choose a far-future goal while direct research
    # actions are available.
    direct_research = [
        action for action in legal
        if _normalize_tech_action(action).startswith("research tech")
    ]
    pool = direct_research or list(legal)
    if len(pool) <= limit:
        return list(pool)
    selected: List[str] = []

    def add_matches(query: str) -> None:
        terms = _tech_terms(_normalize_tech_action(query))
        if not terms:
            return
        for action in pool:
            if terms.issubset(_tech_terms(_normalize_tech_action(action))):
                _append_unique(selected, action, limit)

    for focus in tech_focus:
        add_matches(focus)
        if len(selected) >= limit:
            return selected

    for default in (
        "Pottery",
        "Bronze Working",
        "Alphabet",
        "Currency",
        "The Wheel",
        "Engineering",
    ):
        add_matches(default)
        if len(selected) >= limit:
            return selected

    for action in pool:
        if "research" in _normalize_tech_action(action):
            _append_unique(selected, action, limit)
            if len(selected) >= limit:
                return selected
    for action in pool:
        _append_unique(selected, action, limit)
        if len(selected) >= limit:
            return selected
    return selected


def _append_unique(items: List[str], value: str, limit: int) -> None:
    if value not in items and len(items) < limit:
        items.append(value)


def _chat_and_match_tech(client: OllamaClient,
                         messages: List[dict],
                         legal: List[str],
                         temperature: Optional[float] = None) -> Optional[str]:
    matched, _parsed, _repaired = _chat_and_match_tech_response(
        client, messages, legal, temperature=temperature
    )
    return matched


def _chat_and_match_tech_response(client: OllamaClient,
                                  messages: List[dict],
                                  legal: List[str],
                                  temperature: Optional[float] = None
                                  ) -> tuple[Optional[str], Optional[TechChoiceResponse], bool]:
    try:
        if temperature is None:
            data = client.chat_json(messages)
        else:
            try:
                data = client.chat_json(messages, temperature=temperature)
            except TypeError:
                data = client.chat_json(messages)
        parsed = TechChoiceResponse.model_validate(data)
    except Exception:
        repair = local_legal_action_repair(
            data if "data" in locals() else None,
            legal,
            primary_field="tech",
            aliases=("action", "choice", "selection", "research"),
            matcher=_match_legal_tech_action,
        )
        if repair is None:
            return None, None, False
        parsed = TechChoiceResponse(
            tech=repair.candidate,
            reason=f"local repair from {repair.source_field}",
        )
        return repair.action, parsed, True
    match = _match_legal_tech_action(parsed.tech.strip(), legal)
    return match, parsed, bool(match is not None and match != parsed.tech.strip())


def _match_legal_tech_action(pick: str, legal: List[str]) -> Optional[str]:
    """Map LLM tech intent onto the exact Freeciv legal action string.

    Freeciv tech action suffixes are rule IDs, and small LLMs often preserve
    the semantic tech name while hallucinating that suffix. We accept exact
    matches first, then match normalized action text with trailing numeric IDs
    removed, then fall back to a unique tech-name containment match.
    """
    if pick in legal:
        return pick
    norm_pick = _normalize_tech_action(pick)
    if not norm_pick:
        return None
    normalized_legal = {
        _normalize_tech_action(action): action
        for action in legal
    }
    if norm_pick in normalized_legal:
        return normalized_legal[norm_pick]

    pick_terms = _tech_terms(norm_pick)
    if not pick_terms:
        return None
    matches = [
        action for action in legal
        if pick_terms.issubset(_tech_terms(_normalize_tech_action(action)))
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def _normalize_tech_action(text: str) -> str:
    parts = [
        part for part in str(text or "").lower().replace("_", " ").split()
        if part
    ]
    while parts and parts[-1].isdigit():
        parts.pop()
    return " ".join(parts)


def _tech_terms(text: str) -> set:
    stop = {"set", "tech", "goal", "research"}
    return {part for part in str(text or "").split() if part not in stop}


def _science_cache_key(ctx, legal: List[str], same_turn: bool) -> tuple:
    goals = ctx.blackboard.goals.normalized()
    prefix = ()
    if same_turn:
        prefix = ("turn", turn_from_context(ctx))
    return prefix + (
        round(goals.expansion_weight, 2),
        round(goals.military_weight, 2),
        round(goals.tech_weight, 2),
        round(goals.diplomacy_weight, 2),
        tuple(goals.tech_focus[:4]),
        tuple(sorted(legal)),
    )


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
