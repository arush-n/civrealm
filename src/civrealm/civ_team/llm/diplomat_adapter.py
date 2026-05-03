"""Ollama Diplomat: picks one legal diplomacy action, stance-aware."""
from __future__ import annotations

from typing import List, Optional, Sequence

from civrealm.civ_team.foreign_relations import (
    infer_diplomacy_target,
    relation_for_target,
)
from civrealm.civ_team.llm.budget import (
    LLMCallBudget,
    LLMBudgetConfig,
    LLMCallSkipped,
    legal_set_too_large,
    mark_call,
    mark_skip,
    turn_from_context,
)
from civrealm.civ_team.llm.cache import LRUCache
from civrealm.civ_team.llm.action_repair import local_legal_action_repair
from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig
from civrealm.civ_team.llm.opponent_dossier import primary_rival_dossier
from civrealm.civ_team.llm.runtime import build_adapter_runtime
from civrealm.civ_team.llm.swarm_runtime import (
    build_swarm_context,
    render_swarm_context,
)
from civrealm.civ_team.llm.schemas import LegalActionChoiceResponse, schema_text
from civrealm.civ_team.llm.context_payload import (
    llm_agent_payload,
    render_llm_agent_payload,
)


SYSTEM_PROMPT = (
    "You are the Diplomat for a civilization in Freeciv. "
    "Choose ONE action from the provided legal list. "
    "Ground the choice in the supplied foreign-relation facts. "
    "Use decision_context to check whether diplomacy should support expansion, "
    "deterrence, or economic compounding. "
    "Use repeated-game reciprocity: cooperate with trustworthy partners, "
    "de-escalate or deter hostile rivals, and avoid unilateral concessions to "
    "high-threat civilizations. "
    "If uncertain, choose the first legal action exactly rather than inventing "
    "a new treaty clause. "
    "Respond with a single JSON object: "
    '{"action": "<exact action name from legal list>", "reason": "<short>"}\n'
    f"Pydantic JSON schema: {schema_text(LegalActionChoiceResponse)}"
)


class OllamaDiplomat:
    def __init__(self, client: Optional[OllamaClient] = None,
                 config: Optional[OllamaConfig] = None,
                 cache_size: int = 256,
                 budget: Optional[LLMCallBudget] = None,
                 budget_config: Optional[LLMBudgetConfig] = None):
        self.cache = LRUCache(capacity=cache_size)
        self.budget_config = budget_config or (
            budget.config if budget is not None else LLMBudgetConfig()
        )
        runtime = build_adapter_runtime(
            "diplomat",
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

    def choose_dipl(self, ctx, ctrl_type: str, actor_id: int,
                    legal: List[str]) -> Optional[str]:
        g = ctx.blackboard.goals
        target_player = infer_diplomacy_target(
            actor_id,
            " ".join(legal),
            ctx.blackboard.foreign_relations,
            own_player_id=ctx.info.get("my_player_id", ctx.blackboard.civ_id),
        )
        relation = relation_for_target(ctx.blackboard.foreign_relations, target_player)
        relation_key = _relation_cache_key(relation)
        key = (ctrl_type, round(g.diplomacy_weight, 1),
               round(g.military_weight, 1), target_player,
               relation_key, tuple(sorted(legal)))
        if not self.budget_config.force_every_step:
            hit = self.cache.get(key)
            if hit is not None:
                ctx.blackboard.bump("llm.cache_hit.diplomat")
                return hit if hit in legal else None
        if legal_set_too_large(legal, self.budget_config):
            mark_skip(ctx, "diplomat", "too_many_legal")
            raise LLMCallSkipped("diplomat", "too_many_legal")
        allowed, reason = self.budget.try_acquire(
            "diplomat", turn_from_context(ctx)
        )
        if not allowed:
            mark_skip(ctx, "diplomat", reason)
            raise LLMCallSkipped("diplomat", reason)
        mark_call(ctx, "diplomat")
        stance = ctx.blackboard.goals.stance or {}
        relation_text = (
            relation.as_dict() if hasattr(relation, "as_dict")
            else (dict(relation) if isinstance(relation, dict) else None)
        )
        swarm_context = build_swarm_context(ctx, "diplomat")
        swarm_text = render_swarm_context(swarm_context)
        agent_payload = render_llm_agent_payload(llm_agent_payload(ctx, "diplomat"))
        dossier = primary_rival_dossier(ctx.blackboard, player_id=target_player)
        dossier_text = f"{dossier}\n\n" if dossier else ""
        if dossier:
            ctx.blackboard.bump("llm.dossier.injected.diplomat")
        user = (
            f"{dossier_text}"
            f"ctrl_type={ctrl_type} actor_id={actor_id}\n"
            f"Target player: {target_player}\n"
            f"Target relation facts: {relation_text}\n"
            f"Strategist diplomacy_weight={ctx.blackboard.goals.diplomacy_weight:.2f}  "
            f"military_weight={ctx.blackboard.goals.military_weight:.2f}\n"
            f"Primary rival: {ctx.blackboard.goals.primary_rival_player_id}\n"
            f"Stances: {stance}\n"
            f"Legal actions: {legal}\n\n"
            f"{agent_payload}\n\n"
            f"{swarm_text}\n\n"
            "Pick one. Return JSON {action, reason}."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        action, parsed, repaired = _chat_and_match_dipl_action(
            self.client, messages, legal
        )
        if repaired:
            ctx.blackboard.bump("llm.repair.local.diplomat")
        if action is None:
            ctx.blackboard.bump("llm.retry.diplomat")
            mark_call(ctx, "diplomat")
            repair_user = (
                "Your previous response was not a valid legal diplomacy action. "
                "Return only JSON with action set to one exact item from this list: "
                f"{legal}\n"
                f"If uncertain, choose this exact action: {legal[0]}\n"
                'Example: {"action": "meet Player 2", "reason": "legal contact"}'
            )
            action, parsed, repaired = _chat_and_match_dipl_action(
                self.client,
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": repair_user},
                ],
                legal,
                temperature=0.0,
            )
            if repaired:
                ctx.blackboard.bump("llm.repair.local.diplomat")
        if action is not None and parsed is not None:
            ctx.blackboard.record_llm_output(
                "diplomat",
                f"{parsed.reason} -> {action}",
                payload={
                    "action": parsed.action,
                    "matched_action": action,
                    "reason": parsed.reason,
                    "target_player": target_player,
                },
            )
            if not self.budget_config.force_every_step:
                self.cache.put(key, action)
            return action
        return None


def _relation_cache_key(relation) -> tuple:
    if relation is None:
        return ()
    if hasattr(relation, "stance"):
        return (
            getattr(relation, "stance", "unknown"),
            round(float(getattr(relation, "threat", 0.0)), 1),
            round(float(getattr(relation, "trust", 0.5)), 1),
            getattr(relation, "diplomatic_state", "unknown"),
        )
    if isinstance(relation, dict):
        return (
            relation.get("stance", "unknown"),
            round(float(relation.get("threat", 0.0)), 1),
            round(float(relation.get("trust", 0.5)), 1),
            relation.get("diplomatic_state", "unknown"),
        )
    return ()


def _chat_and_match_dipl_action(client: OllamaClient,
                                messages: List[dict],
                                legal: List[str],
                                temperature: Optional[float] = None
                                ) -> tuple[Optional[str], Optional[LegalActionChoiceResponse], bool]:
    try:
        if temperature is None:
            data = client.chat_json(messages)
        else:
            try:
                data = client.chat_json(messages, temperature=temperature)
            except TypeError:
                data = client.chat_json(messages)
        parsed = LegalActionChoiceResponse.model_validate(data)
    except Exception:
        repair = local_legal_action_repair(
            data if "data" in locals() else None,
            legal,
            primary_field="action",
            aliases=("choice", "selection", "diplomacy_action"),
            matcher=_match_legal_dipl_action,
        )
        if repair is None:
            return None, None, False
        parsed = LegalActionChoiceResponse(
            action=repair.candidate,
            reason=f"local repair from {repair.source_field}",
        )
        return repair.action, parsed, True
    action = parsed.action.strip()
    match = _match_legal_dipl_action(action, legal)
    return match, parsed, bool(match is not None and match != action)


def _match_legal_dipl_action(pick: str, legal: List[str] | Sequence[str]) -> Optional[str]:
    if pick in legal:
        return str(pick)
    normalized = {_norm(action): action for action in legal}
    return normalized.get(_norm(pick))


def _norm(text: str) -> str:
    return " ".join(str(text or "").lower().replace("_", " ").split())
