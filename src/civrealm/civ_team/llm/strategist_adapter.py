"""Ollama Strategist: turns game state into a GoalVector."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

from civrealm.civ_team.blackboard import GoalVector
from civrealm.civ_team.llm.budget import (
    LLMCallBudget,
    LLMBudgetConfig,
    mark_call,
)
from civrealm.civ_team.foreign_relations import relation_summary
from civrealm.civ_team.llm.swarm_runtime import (
    build_swarm_context,
    render_swarm_context,
)
from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig
from civrealm.civ_team.llm.runtime import build_adapter_runtime
from civrealm.civ_team.llm.schemas import GoalVectorResponse, goal_vector_format_schema
from civrealm.civ_team.llm.strategist_prompts import (
    SYSTEM_PROMPT,
    TINY_SYSTEM_PROMPT,
    tiny_strategist_prompt_enabled,
    tiny_user_prompt,
)
from civrealm.civ_team.llm.strategist_support import (
    few_shot_prefix,
    phase_temperature,
)
from civrealm.civ_team.llm.goal_contract import (
    contract_problem,
    contract_repair_messages,
)
from civrealm.civ_team.llm.goal_repair import local_contract_repair
from civrealm.civ_team.llm.context_payload import (
    llm_agent_payload,
    render_llm_agent_payload,
)
from civrealm.civ_team.llm.few_shot_bank import FewShotBank
from civrealm.civ_team.llm.opponent_dossier import primary_rival_dossier
from civrealm.civ_team.runtime.domain_model.state_summary import count_entities


def _structured_output_enabled() -> bool:
    return os.getenv("CIVTEAM_OLLAMA_STRUCTURED_OUTPUT", "").lower() in {
        "1", "true", "yes", "on",
    }


class OllamaStrategist:
    def __init__(self, client: Optional[OllamaClient] = None,
                 config: Optional[OllamaConfig] = None,
                 budget: Optional[LLMCallBudget] = None,
                 budget_config: Optional[LLMBudgetConfig] = None):
        self.budget_config = budget_config or (
            budget.config if budget is not None else LLMBudgetConfig()
        )
        runtime = build_adapter_runtime(
            "strategist",
            client=client,
            config=config,
            budget=budget,
            budget_config=self.budget_config,
            temperature=0.2,
            num_ctx=3072,
            timeout=30.0,
        )
        self.budget_config = runtime.budget_config
        self.budget = runtime.budget
        self.client = runtime.client
        self.few_shot = FewShotBank.from_env()
        if _structured_output_enabled() and self.client.cfg.format_schema is None:
            self.client.cfg.format_schema = goal_vector_format_schema()

    def plan(self, ctx) -> GoalVector:
        info = ctx.info or {}
        turn = info.get("turn", 0)
        n_cities = count_entities(info, ctx.observation, "city")
        n_units = count_entities(info, ctx.observation, "unit")
        n_enemy_units = count_entities(info, ctx.observation, "others_unit")
        n_enemy_cities = count_entities(info, ctx.observation, "others_city")
        tiny_prompt = tiny_strategist_prompt_enabled(self.client)
        event_limit = 3 if tiny_prompt else self.budget_config.max_recent_events
        recent_events = ctx.blackboard.recent_events[-event_limit:]
        recent = "\n".join(f"- {e}" for e in recent_events) or "(none)"
        relations = relation_summary(ctx.blackboard.foreign_relations)
        if tiny_prompt:
            user = tiny_user_prompt(
                turn, n_cities, n_units, n_enemy_units, n_enemy_cities,
                relations, recent, ctx,
            )
            system = TINY_SYSTEM_PROMPT
        else:
            swarm_context = build_swarm_context(ctx, "strategist")
            swarm_text = render_swarm_context(swarm_context, max_chars=2200)
            agent_payload = render_llm_agent_payload(llm_agent_payload(ctx, "strategist"))
            user = (
                f"Turn {turn}. State summary:\n"
                f"- own cities: {n_cities}\n"
                f"- own units: {n_units}\n"
                f"- visible enemy units: {n_enemy_units}\n"
                f"- visible enemy cities: {n_enemy_cities}\n"
                f"Foreign civilizations:\n{relations}\n"
                f"Recent events:\n{recent}\n\n"
                f"{agent_payload}\n\n"
                f"{swarm_text}\n\n"
                "Return the JSON GoalVector now."
            )
            system = SYSTEM_PROMPT

        dossier = primary_rival_dossier(ctx.blackboard)
        if dossier:
            user = f"{dossier}\n\n{user}"
            ctx.blackboard.bump("llm.dossier.injected.strategist")

        few_shot_block = few_shot_prefix(
            self.few_shot, ctx, n_cities, n_enemy_units,
            max_chars=220 if tiny_prompt else 1600,
        )
        if few_shot_block:
            user = f"{few_shot_block}\n\n{user}"
            ctx.blackboard.bump("llm.few_shot.injected.strategist")

        mark_call(ctx, "strategist")
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        temperature = phase_temperature(ctx)
        data = _chat_goal_json_with_retry(
            self.client, messages, info, ctx, temperature=temperature,
        )
        return _dict_to_goal(data)


def _dict_to_goal(d: Dict[str, Any]) -> GoalVector:
    return GoalVectorResponse.model_validate(d if isinstance(d, dict) else {}).to_goal_vector()


def _chat_goal_json_with_retry(client: OllamaClient,
                               messages,
                               info: Dict[str, Any],
    ctx, *, temperature: Optional[float] = None) -> Any:
    try:
        data = _chat_json(client, messages, temperature=temperature)
        problem = contract_problem(data, ctx)
        if problem:
            local_fix = local_contract_repair(data, ctx)
            if local_fix is not None:
                ctx.blackboard.bump("llm.repair.local.strategist")
                return local_fix
            ctx.blackboard.bump("llm.retry.strategist.contract")
            return _chat_json(
                client,
                contract_repair_messages(data, problem, ctx),
                temperature=0.0,
            )
        return data
    except Exception as first_exc:
        compact_messages = [
            {
                "role": "system",
                "content": (
                    "Return ONLY one valid JSON object. Numeric fields must be numbers. "
                    "Arrays must be arrays. No markdown, no prose."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Freeciv strategist goal for current turn. "
                    f"turn={info.get('turn', 0)}. "
                    "Use this exact schema: "
                    '{"expansion":0.45,"military":0.15,"tech":0.25,'
                    '"diplomacy":0.15,"primary_rival":null,"stance":{},'
                    '"tech_focus":["Pottery"],"build_focus":["Granary"],'
                    '"notes":"short grounded reason"}'
                ),
            },
        ]
        ctx.blackboard.bump("llm.retry.strategist")
        try:
            return _chat_json(client, compact_messages, temperature=0.0)
        except Exception as second_exc:
            raise RuntimeError(
                f"strategist JSON failed first={first_exc!r} retry={second_exc!r}"
            ) from second_exc


def _chat_json(client: OllamaClient, messages, **kwargs) -> Any:
    try:
        return client.chat_json(messages, **kwargs)
    except TypeError as exc:
        if kwargs and "unexpected keyword argument" in str(exc):
            return client.chat_json(messages)
        raise
