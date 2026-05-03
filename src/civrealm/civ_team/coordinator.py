"""Coordinator: collects proposals from every role."""
import hashlib
import json
from typing import Any, Dict, List, Mapping

from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.architecture.ownership import annotate_proposal_ownership
from civrealm.civ_team.government.orchestrator import build_government_plan
from civrealm.civ_team.roles.base import BaseRole, RoleContext


MANDATORY_STATE_ADVISORS = {
    "threat_map",
    "settlement_planner",
    "cartographer_logistics",
    "city_health_monitor",
    "territory_manager",
    "intelligence_director",
    "verification_auditor",
    "city_plan",
    "interaction_budget",
}

# Compatibility name for older tests/scripts that import the symbol.
ALWAYS_PUBLISH_ADVISORS = MANDATORY_STATE_ADVISORS


class Coordinator:
    def __init__(self, roles: List[BaseRole]):
        self.roles = roles

    def gather(self, observation: Any, info: Dict[str, Any],
               blackboard: TeamBlackboard,
               allowed_action_sources: set | None = None) -> List[Proposal]:
        ctx = RoleContext(
            observation=observation,
            info=info,
            blackboard=blackboard,
            already_planned_actors=set(blackboard.completed_actors_this_turn),
            allowed_action_sources=allowed_action_sources,
        )
        try:
            build_government_plan(ctx)
        except Exception as exc:
            blackboard.log_event(f"government leader errored: {exc!r}")
        proposals: List[Proposal] = []
        refreshed_after_advisors = False
        advisor_only_probe = not any(
            _is_acting_role(role) or role.name in {"strategist", "utility"}
            for role in self.roles
        )
        for role in self.roles:
            if not advisor_only_probe and not _role_is_scheduled(role, blackboard):
                blackboard.bump(f"government.skip.{role.name}")
                continue
            advisor_digest = _advisor_input_digest(role, ctx)
            if advisor_digest is not None and not _advisor_needs_run(role, blackboard, advisor_digest):
                blackboard.bump(f"advisor.cache_hit.{role.name}")
                continue
            if _is_acting_role(role) and not refreshed_after_advisors:
                _refresh_government_plan_after_advisors(ctx)
                refreshed_after_advisors = True
            try:
                role.on_turn_start(ctx)
                out = role.propose(ctx) or []
            except Exception as exc:
                blackboard.log_event(f"role {role.name} errored: {exc!r}")
                continue
            if advisor_digest is not None:
                blackboard.advisor_input_digests[role.name] = advisor_digest
            for p in out:
                if p is None:
                    continue
                ownership = annotate_proposal_ownership(p)
                if not ownership.ok:
                    blackboard.bump("ownership.rejected")
                    blackboard.log_event(
                        f"ownership rejected {role.name}: {ownership.reason}"
                    )
                    continue
                if ownership.intersection:
                    blackboard.bump(f"ownership.intersection.{ownership.domain}")
                ctx.already_planned_actors.add((p.ctrl_type, p.actor_id))
                proposals.append(p)
        return proposals


def _is_acting_role(role: BaseRole) -> bool:
    handles = getattr(role, "handles_ctrl_types", None)
    return bool(handles)


def _refresh_government_plan_after_advisors(ctx: RoleContext) -> None:
    """Rebuild current-turn plan after advisors have published grounded reports."""
    try:
        build_government_plan(ctx)
        ctx.blackboard.bump("government.plan.refreshed_after_advisors")
    except Exception as exc:
        ctx.blackboard.log_event(
            f"government leader refresh errored after advisors: {exc!r}"
        )


def _role_is_scheduled(role: BaseRole, blackboard: TeamBlackboard) -> bool:
    """Return whether a role should run in the coordinator pass.

    A small set of state-compressor advisors must stay fresh because tensor
    executors consume their reports directly. Other advisors run only when the
    government leader/cabinet calls them, so "subagent called" remains evidence
    of routing rather than a hard-wired trace artifact.
    """
    if getattr(role, "handles_ctrl_types", None):
        return True
    if role.name in MANDATORY_STATE_ADVISORS:
        return True
    always = {"strategist", "utility"}
    if role.name in always:
        return True
    plan = blackboard.government_plan or {}
    calls = plan.get("calls") if isinstance(plan, dict) else []
    if not calls:
        return True
    scheduled = {
        str(row.get("subdepartment"))
        for row in calls
        if isinstance(row, dict)
    }
    return role.name in scheduled


def _advisor_input_digest(role: BaseRole, ctx: RoleContext) -> str | None:
    if _is_acting_role(role) or role.name in {"strategist", "utility"}:
        return None
    payload = {
        "role": role.name,
        "turn": int((ctx.info or {}).get("turn", ctx.blackboard.turn) or 0),
        "my_player_id": (ctx.info or {}).get("my_player_id"),
        "legal": _legal_signature((ctx.info or {}).get("available_actions", {})),
        "obs": _entity_signature(ctx.observation),
        "goals": ctx.blackboard.goals.as_dict(),
        "fronts": ctx.blackboard.fronts,
        "foreign_relations": ctx.blackboard.foreign_relations_as_dict(),
        "latent_requests": list(ctx.blackboard.latent_requests[-8:]),
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


def _advisor_needs_run(role: BaseRole,
                       blackboard: TeamBlackboard,
                       digest: str) -> bool:
    return blackboard.advisor_input_digests.get(role.name) != digest


def _legal_signature(available_actions: Any) -> Dict[str, Any]:
    if not isinstance(available_actions, Mapping):
        return {}
    out: Dict[str, Any] = {}
    for ctrl_type, actors in available_actions.items():
        if not isinstance(actors, Mapping):
            continue
        rows = []
        for actor_id, actions in actors.items():
            if not isinstance(actions, Mapping):
                continue
            rows.append([
                str(actor_id),
                sorted(str(name) for name, ok in actions.items() if ok)[:16],
            ])
        out[str(ctrl_type)] = sorted(rows)
    return out


def _entity_signature(observation: Any) -> Dict[str, Any]:
    if not isinstance(observation, Mapping):
        return {}
    out: Dict[str, Any] = {}
    for key in ("city", "unit", "others_city", "others_unit", "player", "others_player"):
        value = observation.get(key)
        if isinstance(value, Mapping):
            out[key] = {
                "count": len(value),
                "ids": sorted(str(item) for item in value.keys())[:32],
            }
    return out
