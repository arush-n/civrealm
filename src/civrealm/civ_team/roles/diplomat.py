"""Diplomat: dipl/player ctrl_types via Ollama or heuristic."""
from typing import List

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.interaction import (
    ActionDecision,
    DecisionSource,
    coerce_decision,
    proposal_from_decision,
)
from civrealm.civ_team.foreign_relations import (
    diplomacy_grounding,
    infer_diplomacy_target,
    rank_diplomacy_actions,
    relation_for_target,
)
from civrealm.civ_team.llm.budget import LLMCallSkipped
from civrealm.civ_team.roles.base import (
    BaseRole, RoleContext, action_source_allowed, legal_actions_for,
)
from civrealm.civ_team.roles.advisors import call_advisor_subagent

SAFE_DIPLOMACY_KEYWORDS = (
    "accept treaty",
    "ceasefire",
    "cease fire",
    "peace",
    "alliance",
    "sharemap",
    "shareseamap",
    "vision",
    "embassy",
    "trade tech",
    "trade gold",
    "meet",
    "withdraw",
)
SAFE_DIRECT_DIPLOMACY_KEYWORDS = (
    "accept treaty",
    "ceasefire",
    "cease fire",
    "meet",
    "withdraw",
)


class DiplomatRole(BaseRole):
    name = "diplomat"
    base_priority = 1.1
    handles_ctrl_types = ["dipl", "player"]

    def __init__(self, llm=None):
        self.llm = llm

    def propose(self, ctx: RoleContext) -> List[Proposal]:
        avail = ctx.info.get("available_actions", {}) or {}
        proposals: List[Proposal] = []
        for ctrl_type in self.handles_ctrl_types:
            if ctrl_type == "player":
                # The only common player action here is chat, which is not a
                # meaningful gameplay move for heuristic control.
                continue
            for actor_id, actions in (avail.get(ctrl_type, {}) or {}).items():
                if (ctrl_type, actor_id) in ctx.already_planned_actors:
                    continue
                legal = legal_actions_for(ctx, ctrl_type, actor_id, actions)
                if not legal:
                    continue
                decision = self._choose(ctx, ctrl_type, actor_id, legal)
                proposal = proposal_from_decision(
                    role_name=self.name,
                    ctrl_type=ctrl_type,
                    actor_id=actor_id,
                    decision=decision,
                    reason=f"diplomat {ctrl_type}:{actor_id}",
                )
                if proposal is not None:
                    proposals.append(proposal)
        return proposals

    def _choose(self, ctx, ctrl_type, actor_id, legal) -> ActionDecision:
        if not getattr(ctx.blackboard, "opponent_beliefs", None):
            try:
                call_advisor_subagent(
                    ctx,
                    "intelligence_director",
                    caller=self.name,
                    payload={
                        "ctrl_type": ctrl_type,
                        "actor_id": actor_id,
                        "legal_actions": list(legal),
                    },
                )
            except Exception as exc:
                ctx.blackboard.log_event(
                    f"diplomat intelligence director unavailable: {exc!r}"
                )
        target_player = infer_diplomacy_target(
            actor_id,
            " ".join(legal),
            ctx.blackboard.foreign_relations,
            own_player_id=ctx.info.get("my_player_id", ctx.blackboard.civ_id),
        )
        relation = relation_for_target(ctx.blackboard.foreign_relations, target_player)
        metadata = _relation_metadata(target_player, relation)
        metadata["opponent_belief"] = _belief_for_target(
            getattr(ctx.blackboard, "opponent_beliefs", {}) or {},
            target_player,
        )
        if self.llm is not None:
            try:
                pick = self.llm.choose_dipl(ctx, ctrl_type, actor_id, legal)
                decision = coerce_decision(
                    pick,
                    legal,
                    DecisionSource.LLM,
                    default_score=0.75,
                    reason=f"llm diplomat {ctrl_type}:{actor_id}",
                    metadata=metadata,
                )
                if decision.action_name is not None:
                    review = call_advisor_subagent(
                        ctx,
                        "diplomacy_review",
                        caller=self.name,
                        payload={
                            "ctrl_type": ctrl_type,
                            "actor_id": actor_id,
                            "action_name": decision.action_name,
                            "opponent_belief": metadata["opponent_belief"],
                        },
                    )
                    kind = str(review.get("diplomacy_kind", "neutral"))
                    reason = str(review.get("reason", "review unavailable"))
                    disposition = str((review.get("decision") or {}).get("disposition", "allow"))
                    grounded = bool(review.get("grounded", disposition != "veto"))
                    decision.metadata.update({
                        "diplomacy_kind": kind,
                        "game_theory_reason": reason,
                        "review_disposition": disposition,
                    })
                    if grounded and disposition != "veto":
                        return decision
                    ctx.blackboard.bump("fallback.ungrounded_llm_diplomacy")
                    ctx.blackboard.log_event(
                        f"diplomat LLM ungrounded action: "
                        f"{decision.action_name!r} ({reason}; review={disposition})"
                    )
                    # Fall through to grounded heuristic choice.
                else:
                    ctx.blackboard.bump("fallback.invalid_llm")
                    ctx.blackboard.log_event(
                        f"diplomat LLM invalid action: {pick!r}"
                    )
            except LLMCallSkipped as exc:
                ctx.blackboard.log_event(f"diplomat LLM skipped: {exc.reason}")
            except Exception as exc:
                ctx.blackboard.bump("fallback.invalid_llm")
                ctx.blackboard.log_event(f"diplomat LLM failed: {exc!r}")
        if not action_source_allowed(ctx, DecisionSource.HEURISTIC):
            return ActionDecision(
                None,
                0.0,
                DecisionSource.HEURISTIC,
                reason=f"heuristic diplomacy disabled {ctrl_type}:{actor_id}",
                metadata=metadata,
            )
        ranked = rank_diplomacy_actions(_safe_heuristic_actions(legal), relation)
        if ranked:
            score, action, reason = ranked[0]
            _, kind, _ = diplomacy_grounding(action, relation)
            out_metadata = dict(metadata)
            out_metadata.update({
                "diplomacy_kind": kind,
                "game_theory_reason": reason,
            })
            return ActionDecision(
                action,
                score,
                DecisionSource.HEURISTIC,
                reason=f"safe diplomacy {ctrl_type}:{actor_id}",
                metadata=out_metadata,
            )
        return ActionDecision(
            None,
            0.0,
            DecisionSource.HEURISTIC,
            reason=f"no safe diplomacy {ctrl_type}:{actor_id}",
        )


def _norm(text: str) -> str:
    return text.lower().replace("_", " ")


def _safe_heuristic_actions(legal) -> List[str]:
    safe = []
    for action in legal:
        norm = _norm(action)
        if norm.startswith("remove clause "):
            continue
        if norm.startswith("add clause ") and any(
            key in norm for key in SAFE_DIPLOMACY_KEYWORDS
        ):
            safe.append(action)
            continue
        if any(key in norm for key in SAFE_DIRECT_DIPLOMACY_KEYWORDS):
            safe.append(action)
    return safe


def _relation_metadata(target_player, relation) -> dict:
    if relation is None:
        return {"target_player": target_player}
    return {
        "target_player": target_player,
        "target_stance": getattr(relation, "stance", "unknown"),
        "target_threat": getattr(relation, "threat", 0.0),
        "target_trust": getattr(relation, "trust", 0.5),
        "target_strategy": getattr(relation, "strategy", "cautious_probe"),
    }


def _belief_for_target(opponent_beliefs, target_player) -> dict:
    for belief in (opponent_beliefs or {}).get("beliefs", []):
        if not isinstance(belief, dict):
            continue
        if str(belief.get("player_id")) == str(target_player):
            return dict(belief)
    return {}
