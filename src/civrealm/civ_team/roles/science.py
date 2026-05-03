"""Science: follows strategist tech_focus."""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.interaction import (
    ActionDecision,
    DecisionSource,
    coerce_decision,
    proposal_from_decision,
)
from civrealm.civ_team.llm.budget import LLMCallSkipped
from civrealm.civ_team.roles.base import (
    BaseRole, RoleContext, action_source_allowed, legal_actions_for,
)


class ScienceRole(BaseRole):
    name = "science"
    base_priority = 0.8
    handles_ctrl_types = ["tech"]

    def __init__(self, llm=None):
        self.llm = llm

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = (ctx.info.get("available_actions") or {}).get("tech", {})
        focus = [f.lower() for f in ctx.blackboard.goals.tech_focus]
        proposals: List[Proposal] = []
        for actor_id, actions in avail.items():
            if ("tech", actor_id) in ctx.already_planned_actors:
                continue
            legal = legal_actions_for(ctx, "tech", actor_id, actions)
            if not legal:
                continue
            current_ids = _current_research_ids(ctx)
            if _team_selected_current_research(ctx, current_ids):
                ctx.blackboard.bump("science.current_research.held")
                ctx.blackboard.log_event(
                    f"science held current research for tech:{actor_id}"
                )
                continue
            filtered_legal = _filter_current_research(ctx, legal)
            if len(filtered_legal) < len(legal):
                ctx.blackboard.bump("science.current_research.filtered")
            if not filtered_legal:
                ctx.blackboard.bump("science.current_research.skipped")
                ctx.blackboard.log_event(
                    f"science abstained for tech:{actor_id}; current research already selected"
                )
                continue
            decision = self._choose(ctx, actor_id, filtered_legal, focus)
            proposal = proposal_from_decision(
                role_name=self.name,
                ctrl_type="tech",
                actor_id=actor_id,
                decision=decision,
                reason=f"tech focus={focus[:2]}",
            )
            if proposal is not None:
                proposals.append(proposal)
        return proposals

    def _choose(self, ctx: RoleContext, actor_id, legal: List[str],
                focus: List[str]) -> ActionDecision:
        if self.llm is not None:
            try:
                pick = self.llm.choose_tech(ctx, legal)
                decision = coerce_decision(
                    pick,
                    legal,
                    DecisionSource.LLM,
                    default_score=0.7,
                    reason=f"llm science {actor_id}",
                )
                if decision.action_name is not None:
                    return decision
                ctx.blackboard.bump("fallback.invalid_llm")
                ctx.blackboard.log_event(
                    f"science LLM invalid action: {pick!r}"
                )
            except LLMCallSkipped as exc:
                ctx.blackboard.log_event(f"science LLM skipped: {exc.reason}")
            except Exception as exc:
                ctx.blackboard.bump("fallback.invalid_llm")
                ctx.blackboard.log_event(f"science LLM failed: {exc!r}")
        if not action_source_allowed(ctx, DecisionSource.HEURISTIC):
            return ActionDecision(
                None,
                0.0,
                DecisionSource.HEURISTIC,
                reason="heuristic science proposal disabled by source governance",
            )
        low = {_norm(a): a for a in legal}
        for want in focus:
            for k, orig in low.items():
                if want in k:
                    return ActionDecision(
                        orig,
                        0.5,
                        DecisionSource.HEURISTIC,
                        reason=f"tech focus={want}",
                    )
        return ActionDecision(
            legal[0],
            0.3,
            DecisionSource.HEURISTIC,
            reason="tech fallback",
        )


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")


def _filter_current_research(ctx: RoleContext, legal: List[str]) -> List[str]:
    current = _current_research_ids(ctx)
    if not current:
        return list(legal)
    return [
        action for action in legal
        if _tech_action_id(action) not in current
    ]


def _current_research_ids(ctx: RoleContext) -> set[int]:
    ids = set()
    for source in (ctx.info, ctx.observation):
        if isinstance(source, dict):
            _collect_research_ids(source, ids)
    return ids


def _collect_research_ids(node, ids: set[int]) -> None:
    if not isinstance(node, dict):
        return
    if "researching" in node:
        try:
            ids.add(int(node["researching"]))
        except (TypeError, ValueError):
            pass
    player = node.get("player")
    if isinstance(player, dict):
        if player and all(isinstance(value, dict) for value in player.values()):
            for rec in player.values():
                _collect_research_ids(rec, ids)
        else:
            _collect_research_ids(player, ids)


def _tech_action_id(action: str):
    parts = str(action or "").split()
    if not parts:
        return None
    try:
        return int(parts[-1])
    except ValueError:
        return None


def _team_selected_current_research(ctx: RoleContext, current_ids: set[int]) -> bool:
    if not current_ids:
        return False
    for record in reversed(getattr(ctx.blackboard, "interaction_trace", []) or []):
        if record.get("role") != "science":
            continue
        action = record.get("action") or {}
        if action.get("ctrl_type") != "tech":
            continue
        chosen_id = _tech_action_id(str(action.get("action_name") or ""))
        return chosen_id in current_ids
    return False
