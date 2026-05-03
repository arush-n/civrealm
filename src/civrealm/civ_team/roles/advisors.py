"""Non-acting advisor roles that optimize coordination between agents.

These are deliberately lightweight "sub-agents": they do not call LLMs, do not
call the env, and never emit executable actions. They translate observations
and blackboard state into shared features that tensor policies, LLM prompts,
and the arbiter can all consume.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Type

from civrealm.civ_team.roles.base import BaseRole, RoleContext
from civrealm.civ_team.foreign_relations import (
    diplomacy_action_kind,
    diplomacy_grounding,
    infer_diplomacy_target,
    relation_for_target,
)
from civrealm.civ_team.government.review import (
    adjudicate_review,
    make_latent_request,
    submit_latent_request,
)


class ThreatMapAdvisor(BaseRole):
    """Summarize opponent pressure into a compact front model."""

    name = "threat_map"
    purpose = "compress opponent pressure into front posture"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        relations = ctx.blackboard.foreign_relations or {}
        hostile_players = []
        primary_rival = None
        max_threat = 0.0
        mean_trust = 0.5
        if relations:
            trusts = []
            for player_id, relation in relations.items():
                threat = _float(_attr(relation, "threat", 0.0), 0.0)
                trust = _float(_attr(relation, "trust", 0.5), 0.5)
                stance = str(_attr(relation, "stance", "unknown"))
                trusts.append(trust)
                if threat > max_threat:
                    max_threat = threat
                    primary_rival = _safe_int(player_id, None)
                if stance == "hostile" or threat >= 0.65:
                    hostile_players.append(_safe_int(player_id, player_id))
            mean_trust = sum(trusts) / max(len(trusts), 1)

        posture = "normal"
        if max_threat >= 0.75:
            posture = "turtle"
        elif max_threat >= 0.45:
            posture = "deter"
        elif mean_trust >= 0.70:
            posture = "cooperate"

        fronts = {
            "max_threat": max_threat,
            "mean_trust": mean_trust,
            "primary_rival": primary_rival,
            "hostile_players": hostile_players,
            "defense_posture": posture,
        }
        ctx.blackboard.set_shared_state("fronts", fronts, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key="latest_fronts",
            value=fronts,
            writer=self.name,
            tags=["fronts", "advisor", "llm_to_tensor"],
        )
        ctx.blackboard.bump("advisor.threat_map")
        ctx.blackboard.record_coordination("threat_map", fronts)
        _publish(ctx, self.name, self.purpose, fronts, caller, payload)
        return fronts


class CityPlanAdvisor(BaseRole):
    """Create per-city production intent for Governor and learned policies."""

    name = "city_plan"
    purpose = "assign each city a production focus"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        goals = ctx.blackboard.goals.normalized()
        fronts = ctx.blackboard.fronts or {}
        max_threat = _float(fronts.get("max_threat", 0.0), 0.0)
        plans: Dict[Any, Dict[str, Any]] = {}

        for city_id, city in _own_city_records(ctx).items():
            size = _float(city.get("size", city.get("population", 1)), 1.0)
            options = _city_options(ctx, city_id)
            focus, keywords, reason = _city_focus(
                goals,
                max_threat,
                size,
                options,
                _report_data(ctx, "settlement_planner"),
                _report_data(ctx, "defense_planner"),
            )
            plans[city_id] = {
                "focus": focus,
                "keywords": keywords,
                "threat": max_threat,
                "size": size,
                "reason": reason,
            }

        ctx.blackboard.set_shared_state("city_plans", plans, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key="latest_city_plans",
            value={str(k): v for k, v in plans.items()},
            writer=self.name,
            tags=["city_plans", "advisor", "llm_to_tensor"],
        )
        ctx.blackboard.bump("advisor.city_plan")
        ctx.blackboard.record_coordination(
            "city_plan",
            {"city_count": len(plans), "max_threat": max_threat},
        )
        report = {
            "city_count": len(plans),
            "plans": {str(k): v for k, v in plans.items()},
            "max_threat": max_threat,
        }
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class InteractionBudgetAdvisor(BaseRole):
    """Set cheap routing flags for LLM/tensor interaction at scale."""

    name = "interaction_budget"
    purpose = "route expensive reasoning only to high-value decisions"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        goals = ctx.blackboard.goals.normalized()
        fronts = ctx.blackboard.fronts or {}
        max_threat = _float(fronts.get("max_threat", 0.0), 0.0)
        action_economy = _action_economy_plan(ctx, max_threat)
        proposal_budget = "tiny"
        if max_threat >= 0.65 or goals.diplomacy_weight >= 0.35:
            proposal_budget = "normal"
        if max_threat >= 0.80:
            proposal_budget = "emergency"

        flags = {
            "llm_budget_mode": proposal_budget,
            "prefer_tensor_for_units": True,
            "prefer_llm_for_diplomacy": goals.diplomacy_weight >= 0.30,
            "need_diplomacy": bool(ctx.blackboard.foreign_relations)
            and goals.diplomacy_weight >= 0.20,
            "need_defense": max_threat >= 0.45,
            "action_economy_mode": action_economy["mode"],
            "unit_micro_budget": action_economy["unit_micro_budget"],
            "action_economy_pressure": action_economy["pressure"],
        }
        ctx.blackboard.set_shared_state("strategic_flags", flags, self.name)
        ctx.blackboard.set_shared_state("action_economy_plan", action_economy, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key="latest_flags",
            value={
                "strategic_flags": flags,
                "action_economy_plan": action_economy,
            },
            writer=self.name,
            tags=["strategic_flags", "advisor", "routing"],
        )
        ctx.blackboard.bump("advisor.interaction_budget")
        ctx.blackboard.record_coordination(
            "interaction_budget",
            {"flags": flags, "action_economy_plan": action_economy},
        )
        report = dict(flags)
        report["action_economy_plan"] = action_economy
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class SettlementAdvisor(BaseRole):
    """Plan expansion pressure without owning settler actions."""

    name = "settlement_planner"
    purpose = "decide whether expansion needs settlers, workers, or consolidation"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        goals = ctx.blackboard.goals.normalized()
        cities = _own_city_records(ctx)
        city_count = len(cities)
        target_cities = _target_city_floor(ctx, city_count, goals)
        available_units = (ctx.info.get("available_actions") or {}).get("unit", {}) or {}
        settle_actions = 0
        worker_actions = 0
        for actions in available_units.values():
            names = " ".join(str(k).lower().replace("_", " ")
                             for k, ok in (actions or {}).items() if ok)
            if "build city" in names:
                settle_actions += 1
            if any(word in names for word in ("build road", "irrigation", "mine")):
                worker_actions += 1
        projected_city_count = city_count + settle_actions
        if city_count < target_cities:
            if settle_actions == 0:
                posture = "produce_settlers"
                build_keywords = ["settlers", "granary"]
            elif projected_city_count < target_cities:
                posture = "execute_and_produce_settlers"
                build_keywords = ["settlers", "granary", "workers"]
            else:
                posture = "execute_settlement"
                build_keywords = ["granary", "workers"]
        elif worker_actions == 0:
            posture = "produce_workers"
            build_keywords = ["workers", "granary"]
        else:
            posture = "consolidate"
            build_keywords = ["granary", "marketplace"]
        report = {
            "posture": posture,
            "city_count": city_count,
            "target_cities": target_cities,
            "projected_city_count": projected_city_count,
            "settler_action_count": settle_actions,
            "worker_action_count": worker_actions,
            "build_keywords": build_keywords,
        }
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class MechanicsTutorAdvisor(BaseRole):
    """Pass high-level Freeciv mechanic hints upward without choosing actions."""

    name = "mechanics_tutor"
    purpose = "surface mechanics-aware strategic hints for parent departments"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cities = _own_city_records(ctx)
        city_count = len(cities)
        available = ctx.info.get("available_actions") or {}
        unit_actions = available.get("unit", {}) or {}
        settle_actions = sum(
            1
            for actions in unit_actions.values()
            if any("build city" in str(name).lower().replace("_", " ")
                   for name, ok in (actions or {}).items() if ok)
        )
        turn = _safe_int(ctx.info.get("turn", ctx.blackboard.turn), 0) or 0
        hints: List[str] = []
        severity = 0.0
        if turn <= 50 and city_count < 3:
            hints.append(
                "Early Freeciv growth bottleneck: convert settlers into a third city, "
                "then keep cities producing settlers/workers until expansion stabilizes."
            )
            severity = 0.55 if settle_actions == 0 else 0.70
        if city_count >= 2 and settle_actions == 0:
            hints.append(
                "If no legal build-city action is visible, parent should ask governor "
                "and settlement planner whether production is creating future settlers."
            )
            severity = max(severity, 0.45)
        report = {
            "city_count": city_count,
            "settler_action_count": settle_actions,
            "hints": hints,
            "severity": severity,
            "mechanic_refs": [
                "Freeciv early expansion depends on city count, settlers, workers, and roads.",
                "Hints are advisory context; tensor/LLM actors must still choose legal env actions.",
            ],
        }
        if severity >= 0.35:
            request = make_latent_request(
                ctx.blackboard,
                sender=self.name,
                parent="government_leader",
                request_type="strategic_hint",
                severity=severity,
                confidence=0.80,
                subject={"domain": "early_expansion", "city_count": city_count},
                suggested_departments=["interior"],
                suggested_subdepartments=["settlement_planner", "city_plan"],
                reason="mechanics tutor detected slow early expansion",
                evidence={"hints": hints, "settler_action_count": settle_actions},
            )
            submit_latent_request(ctx.blackboard, request)
            ctx.blackboard.bump("hint.mechanics.early_expansion")
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class PublicMoodAdvisor(BaseRole):
    """Track domestic legitimacy pressure without controlling cities."""

    name = "public_mood"
    purpose = "summarize domestic consent, growth frustration, and legitimacy pressure"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cities = _own_city_records(ctx)
        city_count = len(cities)
        turn = _safe_int(ctx.info.get("turn", ctx.blackboard.turn), 0) or 0
        fronts = ctx.blackboard.fronts or {}
        threat = _float(fronts.get("max_threat", 0.0), 0.0)
        expansion_goal = _float(ctx.blackboard.goals.as_dict().get("expansion", 0.25), 0.25)
        slow_growth = turn >= 18 and city_count < 3 and expansion_goal >= 0.25
        emergency_pressure = threat >= 0.70
        consent = max(
            0.0,
            min(
                1.0,
                0.72
                + min(0.18, city_count * 0.03)
                - (0.22 if slow_growth else 0.0)
                - (0.18 if emergency_pressure else 0.0),
            ),
        )
        mood = "confident"
        if consent < 0.45:
            mood = "restless"
        elif consent < 0.62:
            mood = "watchful"
        report = {
            "mood": mood,
            "consent": round(consent, 4),
            "city_count": city_count,
            "pressure_flags": {
                "slow_growth": slow_growth,
                "emergency_pressure": emergency_pressure,
            },
            "governance_implication": (
                "Parent should ask interior and defense for visible progress."
                if mood != "confident"
                else "Domestic legitimacy is not currently the binding constraint."
            ),
        }
        if consent < 0.55:
            request = make_latent_request(
                ctx.blackboard,
                sender=self.name,
                parent="government_leader",
                request_type="legitimacy_pressure",
                severity=round(1.0 - consent, 4),
                confidence=0.72,
                subject={"mood": mood, "city_count": city_count, "turn": turn},
                suggested_departments=["interior", "defense"],
                suggested_subdepartments=["settlement_planner", "city_plan", "defense_planner"],
                reason="public mood advisor detected low domestic consent",
                evidence=report,
            )
            submit_latent_request(ctx.blackboard, request)
            ctx.blackboard.bump("advisor.public_mood.escalation")
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class AmbitionBrokerAdvisor(BaseRole):
    """Expose career-political pressure so divergence is visible and bounded."""

    name = "ambition_broker"
    purpose = "surface office ambitions, factions, and promotion pressure"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        holders = getattr(getattr(ctx.blackboard, "ecosystem", None), "holders", {}) or {}
        rows = []
        for office, holder in holders.items():
            ambition = _float(getattr(holder, "ambition_score", 0.0), 0.0)
            loyalty = _float(getattr(holder, "loyalty_to_identity", 0.8), 0.8)
            if ambition >= 0.68 or loyalty < 0.72:
                rows.append({
                    "office": str(office),
                    "holder": str(getattr(holder, "name", "")),
                    "faction": str(getattr(holder, "faction", "institutionalist")),
                    "ambition": str(getattr(holder, "ambition", "serve_office")),
                    "ambition_score": round(ambition, 4),
                    "loyalty_to_identity": round(loyalty, 4),
                    "temperament": str(getattr(holder, "temperament", "pragmatic administrator")),
                })
        rows.sort(key=lambda row: (row["ambition_score"], -row["loyalty_to_identity"]), reverse=True)
        dominant_factions = _counts(row["faction"] for row in rows)
        report = {
            "ambitious_holders": rows[:6],
            "dominant_factions": dominant_factions,
            "career_pressure": "high" if rows and rows[0]["ambition_score"] >= 0.78 else ("moderate" if rows else "low"),
            "governance_implication": (
                "Parent can use council voting and assignments to keep ambition aligned with civilization goals."
                if rows
                else "No office ambition currently requires routing changes."
            ),
        }
        if rows and rows[0]["ambition_score"] >= 0.78:
            request = make_latent_request(
                ctx.blackboard,
                sender=self.name,
                parent="government_leader",
                request_type="career_ambition",
                severity=min(0.85, rows[0]["ambition_score"]),
                confidence=0.70,
                subject=rows[0],
                suggested_departments=["operations", "interior", "foreign_affairs"],
                suggested_subdepartments=["succession_council", "public_mood", "strategy_tutor"],
                reason="ambition broker detected high promotion pressure",
                evidence=report,
            )
            submit_latent_request(ctx.blackboard, request)
            ctx.blackboard.bump("advisor.ambition_broker.escalation")
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class SuccessionCouncilAdvisor(BaseRole):
    """Watch regime continuity and prepare leader-level succession context."""

    name = "succession_council"
    purpose = "detect office turnover risk and preserve institutional continuity"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        holders = getattr(getattr(ctx.blackboard, "ecosystem", None), "holders", {}) or {}
        at_risk = []
        for office, holder in holders.items():
            age = _safe_int(getattr(holder, "age", 0), 0) or 0
            legitimacy = _float(getattr(holder, "legitimacy", 0.5), 0.5)
            ambition = _float(getattr(holder, "ambition_score", 0.35), 0.35)
            loyalty = _float(getattr(holder, "loyalty_to_identity", 0.8), 0.8)
            risk = 0.0
            risk += max(0.0, (age - 62) / 18.0) * 0.45
            risk += max(0.0, 0.45 - legitimacy) * 0.65
            risk += max(0.0, ambition - loyalty) * 0.35
            if risk >= 0.20:
                at_risk.append({
                    "office": str(office),
                    "holder": str(getattr(holder, "name", "")),
                    "age": age,
                    "legitimacy": round(legitimacy, 4),
                    "ambition_score": round(ambition, 4),
                    "loyalty_to_identity": round(loyalty, 4),
                    "succession_risk": round(min(1.0, risk), 4),
                })
        at_risk.sort(key=lambda row: row["succession_risk"], reverse=True)
        report = {
            "at_risk_offices": at_risk[:6],
            "regime_continuity": "fragile" if at_risk and at_risk[0]["succession_risk"] >= 0.55 else "stable",
            "governance_implication": (
                "Parent should keep successor context and identity constraints visible to affected departments."
                if at_risk
                else "No succession-specific routing needed."
            ),
        }
        if at_risk and at_risk[0]["succession_risk"] >= 0.45:
            request = make_latent_request(
                ctx.blackboard,
                sender=self.name,
                parent="government_leader",
                request_type="succession_risk",
                severity=at_risk[0]["succession_risk"],
                confidence=0.78,
                subject=at_risk[0],
                suggested_departments=["operations"],
                suggested_subdepartments=["succession_council", "ambition_broker"],
                reason="succession council detected elevated office turnover risk",
                evidence=report,
            )
            submit_latent_request(ctx.blackboard, request)
            ctx.blackboard.bump("advisor.succession_council.escalation")
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class StrategyTutorAdvisor(BaseRole):
    """Coach long-horizon Freeciv doctrine without hardcoding actions."""

    name = "strategy_tutor"
    purpose = "translate gameplay doctrine into parent-level strategic questions"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        turn = _safe_int(ctx.info.get("turn", ctx.blackboard.turn), 0) or 0
        cities = _own_city_records(ctx)
        city_count = len(cities)
        goals = ctx.blackboard.goals.normalized()
        fronts = ctx.blackboard.fronts or {}
        threat = _float(fronts.get("max_threat", 0.0), 0.0)
        doctrine_questions = []
        if turn <= 60 and city_count < 3:
            doctrine_questions.append(
                "Is the empire converting early turns into city count fast enough?"
            )
        if threat >= 0.55:
            doctrine_questions.append(
                "Does current expansion need escort/defense before the next settlement push?"
            )
        if goals.tech_weight >= 0.35:
            doctrine_questions.append(
                "Which research unlock removes the next bottleneck for expansion or defense?"
            )
        if not doctrine_questions:
            doctrine_questions.append(
                "Which department has the highest marginal payoff this turn?"
            )
        report = {
            "phase": "early_game" if turn <= 60 else "mid_game",
            "city_count": city_count,
            "max_threat": threat,
            "doctrine_questions": doctrine_questions,
            "recommended_parent_checks": [
                "ask settlement_planner about expansion tempo",
                "ask city_plan whether production matches doctrine",
                "ask defense_planner if threats can punish growth",
            ],
            "not_an_action_policy": True,
        }
        severity = 0.50 if turn <= 60 and city_count < 3 else (0.40 if threat >= 0.55 else 0.0)
        if severity > 0.0:
            request = make_latent_request(
                ctx.blackboard,
                sender=self.name,
                parent="government_leader",
                request_type="strategy_tutor_review",
                severity=severity,
                confidence=0.74,
                subject={"phase": report["phase"], "city_count": city_count, "max_threat": threat},
                suggested_departments=["interior", "defense", "science"],
                suggested_subdepartments=["settlement_planner", "city_plan", "defense_planner", "research_planner"],
                reason="strategy tutor found a long-horizon doctrine question",
                evidence=report,
            )
            submit_latent_request(ctx.blackboard, request)
            ctx.blackboard.bump("advisor.strategy_tutor.escalation")
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class DefenseAdvisor(BaseRole):
    """Turn front pressure into defensive production and unit intent."""

    name = "defense_planner"
    purpose = "convert threat/front state into defensive priorities"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        fronts = ctx.blackboard.fronts or {}
        max_threat = _float(fronts.get("max_threat", 0.0), 0.0)
        posture = str(fronts.get("defense_posture", "normal"))
        if max_threat >= 0.75:
            priority = "survive"
            city_keywords = ["city walls", "barracks", "phalanx", "warriors"]
            unit_orders = ["fortify", "sentry", "intercept"]
        elif max_threat >= 0.45:
            priority = "deter"
            city_keywords = ["barracks", "phalanx", "warriors"]
            unit_orders = ["fortify", "sentry"]
        else:
            priority = "patrol"
            city_keywords = ["granary", "barracks"]
            unit_orders = ["explore", "sentry"]
        report = {
            "priority": priority,
            "posture": posture,
            "max_threat": max_threat,
            "primary_rival": fronts.get("primary_rival"),
            "city_keywords": city_keywords,
            "unit_orders": unit_orders,
        }
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class DiplomacyReviewAdvisor(BaseRole):
    """Review treaty actions as an advisor instead of direct role policy."""

    name = "diplomacy_review"
    purpose = "classify treaty/action risk and ask government for veto if needed"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        return None

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = dict(payload or {})
        action_name = str(payload.get("action_name") or payload.get("action") or "")
        actor_id = payload.get("actor_id")
        ctrl_type = str(payload.get("ctrl_type") or "dipl")
        target = infer_diplomacy_target(
            actor_id,
            action_name,
            ctx.blackboard.foreign_relations,
            own_player_id=ctx.info.get("my_player_id", ctx.blackboard.civ_id),
        )
        relation = relation_for_target(ctx.blackboard.foreign_relations, target)
        grounded, kind, reason = diplomacy_grounding(action_name, relation)
        severity = _diplomacy_review_severity(kind, relation, grounded)
        assessment = "allow" if grounded else "veto"
        request = make_latent_request(
            ctx.blackboard,
            sender=self.name,
            parent="foreign_affairs_department",
            request_type="diplomacy_review",
            severity=severity,
            confidence=0.90,
            subject={
                "ctrl_type": ctrl_type,
                "actor_id": actor_id,
                "action_name": action_name,
                "target_player": target,
            },
            suggested_departments=["foreign_affairs", "defense"],
            suggested_subdepartments=["threat_map", "defense_planner"],
            reason=reason,
            evidence={
                "diplomacy_kind": kind,
                "grounded": grounded,
                "target_stance": _attr(relation, "stance", "unknown") if relation else "unknown",
                "target_threat": _float(_attr(relation, "threat", 0.0), 0.0) if relation else 0.0,
                "target_trust": _float(_attr(relation, "trust", 0.5), 0.5) if relation else 0.5,
                "opponent_belief": dict(payload.get("opponent_belief") or {}),
            },
        )
        if assessment != "allow" or severity >= 0.35:
            submit_latent_request(ctx.blackboard, request)
        decision = adjudicate_review(
            ctx.blackboard,
            request,
            base_assessment=assessment,
            reviewers=[self.name, "threat_map", "defense_planner"],
            reason=reason,
        )
        report = {
            "assessment": assessment,
            "decision": decision,
            "diplomacy_kind": kind,
            "grounded": grounded,
            "reason": reason,
            "target_player": target,
        }
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class CartographerLogisticsAdvisor(BaseRole):
    """Compress map, frontier, and route facts into expansion logistics."""

    name = "cartographer_logistics"
    purpose = "summarize spatial logistics for settlers, workers, roads, and scouts"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        obs = ctx.observation if isinstance(ctx.observation, dict) else {}
        cities = _own_city_records(ctx)
        unit_actions = ((ctx.info.get("available_actions") or {}).get("unit", {}) or {})
        settle_actions = _count_matching_actions(unit_actions, ("build city", "found city"))
        movement_actions = _count_matching_actions(
            unit_actions,
            ("move ", "goto", "explore", "auto explore"),
        )
        worker_actions = _count_matching_actions(
            unit_actions,
            ("road", "irrig", "mine", "cultivate", "transform"),
        )
        map_state = obs.get("map", {}) if isinstance(obs.get("map", {}), Mapping) else {}
        known_tiles, seen_tiles, unknown_tiles = _map_visibility_counts(map_state)
        fronts = ctx.blackboard.fronts or {}
        threat = _float(fronts.get("max_threat", 0.0), 0.0)
        target_city_floor = _target_city_floor(
            ctx,
            len(cities),
            ctx.blackboard.goals.normalized(),
        )
        projected_city_count = len(cities) + settle_actions

        if settle_actions and projected_city_count >= target_city_floor:
            priority = "settle_available_unit"
        elif len(cities) < target_city_floor:
            priority = "produce_or_route_settlers"
        elif worker_actions:
            priority = "connect_and_improve_core"
        elif movement_actions:
            priority = "scout_frontier"
        else:
            priority = "wait_for_new_logistics_surface"

        report = {
            "priority": priority,
            "city_count": len(cities),
            "target_city_floor": target_city_floor,
            "projected_city_count": projected_city_count,
            "settler_action_count": settle_actions,
            "worker_action_count": worker_actions,
            "movement_action_count": movement_actions,
            "map_visibility": {
                "known_tiles": known_tiles,
                "seen_tiles": seen_tiles,
                "unknown_tiles": unknown_tiles,
            },
            "route_risk": "high" if threat >= 0.65 else ("guarded" if threat >= 0.35 else "low"),
            "tensor_implication": (
                "engineer should prioritize settlement/recon if legal unit affordances exist; "
                "governor should produce settlers/workers when the surface does not yet exist"
            ),
        }
        ctx.blackboard.set_shared_state("logistics_plan", report, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key="latest_logistics",
            value=report,
            writer=self.name,
            tags=["logistics", "advisor", "llm_to_tensor"],
        )
        if len(cities) < target_city_floor and projected_city_count < target_city_floor:
            request = make_latent_request(
                ctx.blackboard,
                sender=self.name,
                parent="interior_department",
                request_type="logistics_gap",
                severity=0.62,
                confidence=0.78,
                subject={
                    "city_count": len(cities),
                    "target_city_floor": target_city_floor,
                    "projected_city_count": projected_city_count,
                    "settler_action_count": settle_actions,
                },
                suggested_departments=["interior"],
                suggested_subdepartments=["settlement_planner", "city_plan", "cartographer_logistics"],
                reason="map logistics found early expansion pressure without enough settlement pipeline capacity",
                evidence=report,
            )
            submit_latent_request(ctx.blackboard, request)
            ctx.blackboard.bump("advisor.cartographer_logistics.escalation")
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class CityHealthMonitorAdvisor(BaseRole):
    """Detect city health, growth, and population pressure for governors."""

    name = "city_health_monitor"
    purpose = "turn city health, growth, and population risks into bounded notifications"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        city_reports: List[Dict[str, Any]] = []
        worst_risk = 0.0
        option_counts: Dict[str, int] = {}
        for city_id, city in _own_city_records(ctx).items():
            options = _city_options(ctx, city_id)
            size = _city_size(city)
            food_surplus = _city_food_surplus(city)
            unrest = _city_unrest_score(city)
            disease = _city_disease_risk(city)
            blocked_growth = _population_blocked_growth_options(options, size)
            population_pressure = min(1.0, max(0.0, (size - 3.0) / 4.0))
            starvation_pressure = 0.0
            if food_surplus is not None and food_surplus < 0:
                starvation_pressure = min(1.0, abs(food_surplus) / 4.0)
            risk = max(population_pressure, starvation_pressure, unrest, disease)
            worst_risk = max(worst_risk, risk)
            recommended = _city_health_options(
                options,
                size=size,
                food_surplus=food_surplus,
                unrest=unrest,
                disease=disease,
                blocked_growth=blocked_growth,
            )
            for option in recommended:
                option_counts[option] = option_counts.get(option, 0) + 1
            city_reports.append({
                "city_id": str(city_id),
                "size": round(size, 4),
                "food_surplus": food_surplus,
                "risk": round(risk, 4),
                "signals": {
                    "population_pressure": round(population_pressure, 4),
                    "starvation_pressure": round(starvation_pressure, 4),
                    "unrest": round(unrest, 4),
                    "disease_or_pollution": round(disease, 4),
                },
                "legal_option_count": len(options),
                "recommended_options": recommended,
                "growth_blocked": bool(blocked_growth),
                "growth_block_reason": (
                    "size_1_population_cost" if blocked_growth else None
                ),
                "blocked_growth_options": blocked_growth,
            })

        queued_settler = _stage2_queued_settler_report(ctx, city_reports)
        production_bottlenecks = 1 if queued_settler.get("slow_queue") else 0
        if production_bottlenecks:
            worst_risk = max(worst_risk, 0.45)
        status = "healthy"
        growth_blockers = sum(
            1 for report in city_reports if report.get("growth_blocked")
        )
        if worst_risk >= 0.70:
            status = "critical"
        elif worst_risk >= 0.25 or growth_blockers or production_bottlenecks:
            status = "watch"
        report = {
            "status": status,
            "city_count": len(city_reports),
            "worst_risk": round(worst_risk, 4),
            "city_reports": city_reports,
            "option_counts": option_counts,
            "growth_blocker_count": growth_blockers,
            "production_bottleneck_count": production_bottlenecks,
            "queued_settler": queued_settler,
            "tensor_implication": (
                "governor should read this as city-health pressure, not a scripted build order; "
                "legal city actions still decide the exact production choice; "
                "size-one settler/worker blockers mean the city needs growth incubation before population-cost output"
            ),
        }
        ctx.blackboard.set_shared_state("city_health_plan", report, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key=f"turn:{ctx.blackboard.turn}:city_health",
            value=report,
            writer=self.name,
            tags=["city_health", "advisor", status, "llm_to_tensor"],
        )
        if worst_risk >= 0.25 or growth_blockers or production_bottlenecks:
            request = make_latent_request(
                ctx.blackboard,
                sender=self.name,
                parent="interior_department",
                request_type="city_health_warning",
                severity=round(max(worst_risk, 0.35 if growth_blockers else 0.0), 4),
                confidence=0.78,
                subject={
                    "status": status,
                    "city_count": len(city_reports),
                    "growth_blocker_count": growth_blockers,
                    "production_bottleneck_count": production_bottlenecks,
                },
                suggested_departments=["interior", "treasury"],
                suggested_subdepartments=["city_plan", "public_mood", "economy_planner"],
                reason="city health monitor found population, growth, starvation, unrest, or disease pressure",
                evidence=report,
            )
            submit_latent_request(ctx.blackboard, request)
            ctx.blackboard.bump("advisor.city_health_monitor.escalation")
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class TerritoryManagerAdvisor(BaseRole):
    """Create territory-local work orders without selecting unit actions."""

    name = "territory_manager"
    purpose = "split frontier, worker, route, and scouting needs into territory work orders"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        obs = ctx.observation if isinstance(ctx.observation, dict) else {}
        cities = _own_city_records(ctx)
        unit_actions = ((ctx.info.get("available_actions") or {}).get("unit", {}) or {})
        settle_actions = _count_matching_actions(unit_actions, ("build city", "found city"))
        road_actions = _count_matching_actions(unit_actions, ("build road", "road"))
        food_actions = _count_matching_actions(unit_actions, ("irrigation", "cultivate"))
        mine_actions = _count_matching_actions(unit_actions, ("mine",))
        scout_actions = _count_matching_actions(unit_actions, ("move ", "goto", "explore", "auto explore"))
        map_state = obs.get("map", {}) if isinstance(obs.get("map", {}), Mapping) else {}
        known_tiles, seen_tiles, unknown_tiles = _map_visibility_counts(map_state)
        health = getattr(ctx.blackboard, "city_health_plan", {}) or {}
        fronts = ctx.blackboard.fronts or {}
        threat = _float(fronts.get("max_threat", 0.0), 0.0)
        target_city_floor = _target_city_floor(
            ctx,
            len(cities),
            ctx.blackboard.goals.normalized(),
        )

        if settle_actions:
            posture = "settle_frontier_now"
        elif len(cities) < target_city_floor:
            posture = "create_settler_surface"
        elif road_actions or food_actions or mine_actions:
            posture = "connect_and_improve_core"
        elif scout_actions:
            posture = "scout_frontier"
        else:
            posture = "wait_for_unit_surface"
        work_orders = _territory_work_orders(
            posture=posture,
            city_count=len(cities),
            target_city_floor=target_city_floor,
            road_actions=road_actions,
            food_actions=food_actions,
            mine_actions=mine_actions,
            scout_actions=scout_actions,
            unknown_tiles=unknown_tiles,
            city_health_status=str(health.get("status", "unknown")),
            threat=threat,
        )
        report = {
            "posture": posture,
            "city_count": len(cities),
            "target_city_floor": target_city_floor,
            "action_surfaces": {
                "settlement": settle_actions,
                "roads": road_actions,
                "food_improvements": food_actions,
                "mines": mine_actions,
                "scouting": scout_actions,
            },
            "map_visibility": {
                "known_tiles": known_tiles,
                "seen_tiles": seen_tiles,
                "unknown_tiles": unknown_tiles,
            },
            "work_orders": work_orders,
            "route_risk": "high" if threat >= 0.65 else ("guarded" if threat >= 0.35 else "low"),
            "tensor_implication": (
                "engineer should choose among legal unit actions using these territory work-order priorities"
            ),
        }
        ctx.blackboard.set_shared_state("territory_plan", report, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key=f"turn:{ctx.blackboard.turn}:territory",
            value=report,
            writer=self.name,
            tags=["territory", "advisor", posture, "llm_to_tensor"],
        )
        if posture in {"create_settler_surface", "connect_and_improve_core"}:
            request = make_latent_request(
                ctx.blackboard,
                sender=self.name,
                parent="interior_department",
                request_type="territory_work_order",
                severity=0.62 if posture == "create_settler_surface" else 0.45,
                confidence=0.76,
                subject={"posture": posture, "city_count": len(cities)},
                suggested_departments=["interior"],
                suggested_subdepartments=["settlement_planner", "city_plan", "cartographer_logistics"],
                reason="territory manager found a low-level territorial bottleneck",
                evidence=report,
            )
            submit_latent_request(ctx.blackboard, request)
            ctx.blackboard.bump("advisor.territory_manager.escalation")
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class IntelligenceDirectorAdvisor(BaseRole):
    """CICERO-style opponent-belief model for diplomacy and defense."""

    name = "intelligence_director"
    purpose = "infer rival beliefs, likely posture, trust, and negotiation leverage"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        obs = ctx.observation if isinstance(ctx.observation, dict) else {}
        own_player_id = ctx.info.get("my_player_id", ctx.blackboard.civ_id)
        players = _player_records(obs)
        visible_units = _visible_count_by_owner(obs, ("others_unit", "unit"), own_player_id)
        visible_cities = _visible_count_by_owner(obs, ("others_city", "city"), own_player_id)
        beliefs: List[Dict[str, Any]] = []
        for player_id, player in players.items():
            if str(player_id) == str(own_player_id):
                continue
            relation = relation_for_target(ctx.blackboard.foreign_relations, _safe_int(player_id, player_id))
            threat = _float(_attr(relation, "threat", 0.0), 0.0) if relation else 0.0
            trust = _float(_attr(relation, "trust", 0.5), 0.5) if relation else 0.5
            stance = str(_attr(relation, "stance", "unknown")) if relation else "unknown"
            love = _float(player.get("love", player.get("ai_love", 0.0)), 0.0)
            embassy = bool(player.get("embassy_txt") or player.get("embassy") or player.get("has_embassy"))
            unit_count = visible_units.get(str(player_id), 0)
            city_count = visible_cities.get(str(player_id), 0)
            posture = _rival_posture(threat, trust, stance, city_count, unit_count, love)
            uncertainty = max(
                0.05,
                min(
                    0.95,
                    0.72
                    - (0.18 if embassy else 0.0)
                    - min(0.24, 0.04 * (unit_count + city_count))
                    + (0.08 if stance == "unknown" else 0.0),
                ),
            )
            beliefs.append({
                "player_id": str(player_id),
                "stance": stance,
                "trust": round(trust, 4),
                "threat": round(threat, 4),
                "visible_units": unit_count,
                "visible_cities": city_count,
                "score": _safe_int(player.get("score"), None),
                "government": str(player.get("government_name", player.get("government", "unknown"))),
                "researching": str(player.get("researching", player.get("research_name", "unknown"))),
                "embassy": embassy,
                "belief_posture": posture,
                "uncertainty": round(uncertainty, 4),
            })
        beliefs.sort(key=lambda row: (row["threat"], -row["trust"], row["visible_units"]), reverse=True)
        primary = beliefs[0]["player_id"] if beliefs else None
        negotiation_protocol = {
            "belief_first": "infer each rival's likely incentives before sending or accepting deals",
            "intent_grounding": "public treaty proposals should match legal actions and strategic goals",
            "reciprocity": "prefer deals where both sides gain tempo or safety; track broken commitments",
            "verification": "route concessions and aggression through diplomacy_review and verification_auditor",
        }
        report = {
            "primary_rival": primary,
            "beliefs": beliefs[:8],
            "recommended_posture": _negotiation_posture(beliefs),
            "negotiation_protocol": negotiation_protocol,
            "cicero_grounding": (
                "Separate latent beliefs/intentions from language; use strategic reasoning "
                "to choose commitments before generating diplomatic proposals."
            ),
        }
        ctx.blackboard.set_shared_state("opponent_beliefs", report, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key="latest_opponent_beliefs",
            value=report,
            writer=self.name,
            tags=["opponent_beliefs", "advisor", "diplomacy", "cicero"],
        )
        if beliefs and beliefs[0]["threat"] >= 0.65:
            request = make_latent_request(
                ctx.blackboard,
                sender=self.name,
                parent="foreign_affairs_department",
                request_type="rival_belief_alert",
                severity=min(0.90, beliefs[0]["threat"]),
                confidence=1.0 - beliefs[0]["uncertainty"],
                subject=beliefs[0],
                suggested_departments=["foreign_affairs", "defense"],
                suggested_subdepartments=["diplomacy_review", "defense_planner", "intelligence_director"],
                reason="intelligence director found a likely hostile rival posture",
                evidence=report,
            )
            submit_latent_request(ctx.blackboard, request)
            ctx.blackboard.bump("advisor.intelligence_director.escalation")
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class VerificationAuditorAdvisor(BaseRole):
    """Check whether stated plans are improving traceable game outcomes."""

    name = "verification_auditor"
    purpose = "audit whether goals, sources, and outcomes match the intended architecture"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        turn = _safe_int(ctx.info.get("turn", ctx.blackboard.turn), 0) or 0
        cities = _own_city_records(ctx)
        metrics = dict(ctx.blackboard.metrics or {})
        model_actions = _metric_prefix_total(metrics, ("source_action.llm", "source_action.tensor_policy"))
        fallback_actions = _metric_prefix_total(metrics, ("source_action.heuristic", "source_action.utility"))
        total_actions = max(1.0, model_actions + fallback_actions)
        fallback_rate = fallback_actions / total_actions
        latest = ctx.blackboard.interaction_trace[-1] if ctx.blackboard.interaction_trace else {}
        expansion_goal = _float(ctx.blackboard.goals.expansion_weight, 0.0)
        early_expansion_missed = turn >= 20 and expansion_goal >= 0.35 and len(cities) < 3
        growth_stalled = (turn >= 35 and len(cities) < 3) or early_expansion_missed
        fallback_excessive = total_actions >= 5 and fallback_rate > 0.45
        status = "pass"
        if growth_stalled or fallback_excessive:
            status = "warn"
        report = {
            "status": status,
            "city_count": len(cities),
            "fallback_rate": round(fallback_rate, 4),
            "model_action_count": round(model_actions, 4),
            "fallback_action_count": round(fallback_actions, 4),
            "latest_action": {
                key: latest.get(key)
                for key in ("turn", "role", "source", "ctrl_type", "actor_id", "action_name")
                if key in latest
            },
            "checks": {
                "growth_stalled": growth_stalled,
                "early_expansion_missed": early_expansion_missed,
                "fallback_excessive": fallback_excessive,
                "has_government_plan": bool(ctx.blackboard.government_plan),
                "has_subagent_reports": bool(ctx.blackboard.subagent_reports),
            },
        }
        ctx.blackboard.set_shared_state("verification_audit", report, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key=f"turn:{turn}:audit",
            value=report,
            writer=self.name,
            tags=["verification", "advisor", status],
        )
        if status != "pass":
            request = make_latent_request(
                ctx.blackboard,
                sender=self.name,
                parent="operations_department",
                request_type="architecture_audit_warning",
                severity=0.70 if growth_stalled else 0.55,
                confidence=0.82,
                subject={"city_count": len(cities), "fallback_rate": round(fallback_rate, 4)},
                suggested_departments=["operations", "interior"],
                suggested_subdepartments=["verification_auditor", "training_director", "settlement_planner"],
                reason="verification auditor found outcome or source-governance regression",
                evidence=report,
            )
            submit_latent_request(ctx.blackboard, request)
            ctx.blackboard.bump("advisor.verification_auditor.escalation")
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class WarGamesCouncilAdvisor(BaseRole):
    """Cheap abstract counterfactual forecaster for government agenda choice."""

    name = "war_games_council"
    purpose = "forecast agenda tradeoffs without touching the live env"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        goals = ctx.blackboard.goals.normalized()
        fronts = ctx.blackboard.fronts or {}
        logistics = getattr(ctx.blackboard, "logistics_plan", {}) or {}
        threat = _float(fronts.get("max_threat", 0.0), 0.0)
        city_count = len(_own_city_records(ctx))
        can_settle = _float(logistics.get("settler_action_count", 0), 0.0) > 0
        candidates = [
            {
                "agenda": "expansion",
                "score": round(goals.expansion_weight + (0.18 if can_settle else 0.04) - 0.22 * threat, 4),
                "expected_delta": "city tempo improves if settler/growth surfaces exist",
                "risk": "overextension" if threat >= 0.45 else "low",
            },
            {
                "agenda": "defense",
                "score": round(goals.military_weight + 0.55 * threat + (0.10 if city_count >= 2 else 0.0), 4),
                "expected_delta": "survival and deterrence improve; expansion may slow",
                "risk": "stagnation" if threat < 0.35 else "necessary_cost",
            },
            {
                "agenda": "science",
                "score": round(goals.tech_weight + (0.10 if city_count >= 3 else -0.05), 4),
                "expected_delta": "unlock value compounds after growth base exists",
                "risk": "too_early" if city_count < 3 else "low",
            },
            {
                "agenda": "diplomacy",
                "score": round(goals.diplomacy_weight + 0.30 * threat, 4),
                "expected_delta": "may buy safety or information if legal contact exists",
                "risk": "empty_affordance" if not ((ctx.info.get("available_actions") or {}).get("dipl")) else "trust_management",
            },
        ]
        candidates.sort(key=lambda row: row["score"], reverse=True)
        report = {
            "top_agenda": candidates[0]["agenda"] if candidates else "operations",
            "forecasts": candidates,
            "model": "bounded linear abstract forecast",
            "not_live_rollout": True,
        }
        ctx.blackboard.set_shared_state("wargame_forecasts", report, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key=f"turn:{ctx.blackboard.turn}:forecast",
            value=report,
            writer=self.name,
            tags=["war_games", "advisor", report["top_agenda"]],
        )
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class MCTSRolloutPlannerAdvisor(BaseRole):
    """Run bounded abstract agenda forecasts before LLM planning.

    The public role name stays stable for compatibility with existing traces,
    but this is not a full UCT/MCTS implementation. It is a cheap deterministic
    agenda forecaster until extracted-env rollouts are wired in.
    """

    name = "mcts_rollout_planner"
    purpose = "simulate cheap abstract future states for long-horizon agenda pressure"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        forecasts = _abstract_agenda_forecasts(ctx, horizon=6, rollouts_per_action=5)
        best = forecasts[0] if forecasts else {}
        report = {
            "best_action": best.get("action", "stabilize"),
            "best_value": best.get("value", 0.0),
            "forecasts": forecasts,
            "method": "abstract_agenda_forecast",
            "not_live_rollout": True,
            "trusted_for": "attention_routing_only",
            "calibrated_against_live_outcomes": False,
            "limits": {
                "horizon": 6,
                "state_model": "cities/settler_surface/worker_surface/threat/science/infrastructure",
                "purpose": "rank agenda pressure; never mutate the live Freeciv env",
            },
        }
        ctx.blackboard.set_shared_state("rollout_plan", report, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key=f"turn:{ctx.blackboard.turn}:rollout",
            value=report,
            writer=self.name,
            tags=["abstract_rollout", "advisor", str(report["best_action"]), "llm_to_tensor"],
        )
        if best.get("value", 0.0) and best.get("action") in {"expand", "defend", "improve_territory"}:
            request = make_latent_request(
                ctx.blackboard,
                sender=self.name,
                parent="operations_department",
                request_type="rollout_agenda_pressure",
                severity=min(0.80, max(0.35, _float(best.get("value", 0.0), 0.0) / 5.0)),
                confidence=0.64,
                subject={"best_action": best.get("action"), "best_value": best.get("value")},
                suggested_departments=["operations", "interior", "defense"],
                suggested_subdepartments=["war_games_council", "verification_auditor", "settlement_planner"],
                reason="abstract rollout found a preferred future-state agenda",
                evidence=report,
            )
            submit_latent_request(ctx.blackboard, request)
            ctx.blackboard.bump("advisor.mcts_rollout_planner.escalation")
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class HistorianArchivistAdvisor(BaseRole):
    """Compress memory and recent events into durable doctrine."""

    name = "historian_archivist"
    purpose = "turn recent events and memory into concise doctrine for small LLMs"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        recent = list(ctx.blackboard.recent_events[-6:])
        reports = ctx.blackboard.subagent_reports or {}
        lessons: List[str] = []
        settlement = _report_data(ctx, "settlement_planner")
        verification = _report_data(ctx, "verification_auditor")
        intelligence = _report_data(ctx, "intelligence_director")
        if settlement.get("posture"):
            lessons.append(f"Expansion posture is {settlement.get('posture')}.")
        if verification.get("status") == "warn":
            lessons.append("Recent audit warned that source mix or growth is not yet meeting objectives.")
        if intelligence.get("primary_rival") is not None:
            lessons.append(f"Primary rival belief target is player {intelligence.get('primary_rival')}.")
        if not lessons:
            lessons.append("No durable doctrine change; preserve current government plan and avoid context bloat.")
        report = {
            "doctrine_notes": lessons[:5],
            "recent_event_count": len(recent),
            "recent_events": recent,
            "remembered_agents": sorted(reports)[:12],
            "retention_rule": "keep lessons that changed routing, source mix, city count, survival, or diplomacy posture",
        }
        ctx.blackboard.set_shared_state("historical_doctrine", report, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key=f"turn:{ctx.blackboard.turn}:doctrine",
            value=" ".join(report["doctrine_notes"]),
            writer=self.name,
            tags=["history", "doctrine", "advisor"],
        )
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class TrainingDirectorAdvisor(BaseRole):
    """Turn runtime evidence into tensor/LLM training priorities."""

    name = "training_director"
    purpose = "identify which tensor or delegation skill needs more data"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        metrics = dict(ctx.blackboard.metrics or {})
        tensor_counts = {
            key.removeprefix("tensor_agent_action."): value
            for key, value in metrics.items()
            if str(key).startswith("tensor_agent_action.")
        }
        source_counts = {
            key.removeprefix("source_action."): value
            for key, value in metrics.items()
            if str(key).startswith("source_action.")
        }
        weak_skills: List[str] = []
        if source_counts.get("heuristic", 0.0) + source_counts.get("utility", 0.0) > source_counts.get("tensor_policy", 0.0):
            weak_skills.append("tensor_executor_coverage")
        for expected in ("settlement_executor", "city_growth_executor", "field_defense_executor"):
            if tensor_counts.get(expected, 0.0) == 0.0:
                weak_skills.append(expected)
        report = {
            "source_counts": source_counts,
            "tensor_agent_counts": tensor_counts,
            "weak_skills": _dedupe(weak_skills)[:8],
            "recommended_data": [
                "collect teacher traces until third-city timing appears",
                "slice traces by focused tensor executor",
                "promote only when live fallback and city-count metrics improve",
            ],
        }
        ctx.blackboard.set_shared_state("training_priorities", report, self.name)
        ctx.blackboard.write_memory(
            namespace=self.name,
            key=f"turn:{ctx.blackboard.turn}:priorities",
            value=report,
            writer=self.name,
            tags=["training", "advisor", "tensor"],
        )
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class ResearchAdvisor(BaseRole):
    """Produce a compact tech rationale for Strategist and Science."""

    name = "research_planner"
    purpose = "rank technology intent from goals, threats, and legal choices"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        goals = ctx.blackboard.goals.normalized()
        fronts = ctx.blackboard.fronts or {}
        legal_techs = []
        for actions in ((ctx.info.get("available_actions") or {}).get("tech", {}) or {}).values():
            legal_techs.extend(str(k) for k, ok in (actions or {}).items() if ok)
        if _float(fronts.get("max_threat", 0.0), 0.0) >= 0.55:
            queue = ["Bronze Working", "Warrior Code", "The Wheel", "Mathematics"]
            rationale = "threat detected: prioritize deterrence tech"
        elif goals.tech_weight >= 0.35:
            queue = ["Writing", "Literacy", "Currency", "Map Making"]
            rationale = "tech pressure: compound science/economy"
        else:
            queue = ["Pottery", "Currency", "The Wheel", "Map Making"]
            rationale = "balanced early utility"
        if legal_techs:
            legal_set = {x.lower(): x for x in legal_techs}
            queue = [legal_set.get(x.lower(), x) for x in queue]
        report = {
            "queue": queue,
            "legal_count": len(legal_techs),
            "legal_sample": legal_techs[:8],
            "rationale": rationale,
        }
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


class EconomyPlanningAdvisor(BaseRole):
    """Summarize economy/government posture for strategist and economy role."""

    name = "economy_planner"
    purpose = "summarize budget posture and government/tax pressure"

    def propose(self, ctx: RoleContext) -> List:
        return []

    def on_turn_start(self, ctx: RoleContext) -> None:
        self.report(ctx)

    def report(self, ctx: RoleContext, caller: str = "coordinator",
               payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        goals = ctx.blackboard.goals.normalized()
        obs = ctx.observation if isinstance(ctx.observation, dict) else {}
        player = _own_player_record(ctx, obs)
        tax = _float(player.get("tax", 50), 50)
        sci = _float(player.get("science", 50), 50)
        lux = _float(player.get("luxury", 0), 0)
        gov = str(player.get("government_name", player.get("government", "unknown")))
        if goals.tech_weight >= 0.40:
            target = {"science": 70, "tax": 30, "luxury": 0}
            posture = "research"
        elif goals.military_weight >= 0.45:
            target = {"science": 40, "tax": 60, "luxury": 0}
            posture = "mobilize"
        else:
            target = {"science": 50, "tax": 50, "luxury": 0}
            posture = "balanced"
        report = {
            "posture": posture,
            "government": gov,
            "current_rates": {"tax": tax, "science": sci, "luxury": lux},
            "target_rates": target,
            "rationale": "align rates with current strategic weights",
        }
        _publish(ctx, self.name, self.purpose, report, caller, payload)
        return report


def _city_focus(goals: Any, max_threat: float, size: float,
                options: Optional[List[str]] = None,
                settlement: Optional[Dict[str, Any]] = None,
                defense: Optional[Dict[str, Any]] = None):
    defense = defense or {}
    settlement = settlement or {}
    options = options or []
    if defense.get("priority") in {"survive", "deter"}:
        return (
            "defense",
            list(defense.get("city_keywords") or ["city walls", "barracks"]),
            "defense planner requested protective production",
        )
    if settlement.get("posture") in {"produce_settlers", "execute_and_produce_settlers"} and size >= 2:
        return (
            "settler",
            list(settlement.get("build_keywords") or ["settlers", "granary"]),
            "settlement planner requested expansion production",
        )
    if (
        settlement.get("posture") in {"produce_settlers", "execute_and_produce_settlers"}
        and _stage2_settler_pipeline_options(options)
    ):
        return (
            "fourth_city_timing",
            ["settlers", "city-four", "delay-wonder"],
            "target city floor unmet: keep settler pipeline active even from size-one cities",
        )
    if max_threat >= 0.70 or goals.military_weight >= 0.45:
        return (
            "defense",
            ["city walls", "barracks", "phalanx", "warriors"],
            "high threat: convert city production into deterrence",
        )
    if goals.expansion_weight >= max(goals.tech_weight, goals.military_weight) and size >= 2:
        return (
            "settler",
            ["settlers", "workers", "granary"],
            "expansion pressure: grow the city network",
        )
    if goals.expansion_weight >= max(goals.tech_weight, goals.military_weight) and size < 2:
        return (
            "growth_incubation",
            _growth_incubation_keywords(options),
            "expansion pressure: preserve the size-one city until population can safely create settlers/workers",
        )
    if goals.tech_weight >= 0.35:
        return (
            "science",
            ["library", "marketplace", "granary"],
            "tech pressure: improve research economy",
        )
    return (
        "economy",
        ["marketplace", "granary", "library"],
        "balanced posture: compound city value",
    )


def _growth_incubation_keywords(options: List[str]) -> List[str]:
    text = " ".join(str(option).lower().replace("_", " ") for option in options)
    keywords: List[str] = []
    for label, checks in (
        ("granary", ("granary",)),
        ("warriors", ("warriors", "phalanx")),
    ):
        if any(check in text for check in checks):
            keywords.append(label)
    return keywords or ["growth", "food", "low commitment"]


def _stage2_settler_pipeline_options(options: Optional[List[str]]) -> bool:
    text = " ".join(str(option).lower().replace("_", " ") for option in options or [])
    return "produce settlers" in text or "city buy production" in text


def _stage2_queued_settler_report(ctx: RoleContext,
                                  city_reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize the active post-third-city settler queue for advisors."""
    state = getattr(ctx.blackboard, "stage2_settler_timing", {}) or {}
    queue_turn = _safe_int(state.get("queue_turn"), None)
    queue_city_id = state.get("queue_city_id")
    if queue_turn is None or queue_city_id is None or state.get("complete_turn"):
        return {"active": False}

    turn = _safe_int(ctx.info.get("turn"), ctx.blackboard.turn) or ctx.blackboard.turn
    queue_age = max(0, int(turn) - int(queue_turn))
    metrics = getattr(ctx.blackboard, "metrics", {}) or {}
    slow_queue = bool(metrics.get("stage2.settler.slow_queue_pressure")) or queue_age >= 12
    city_id_text = str(queue_city_id)
    city_report = next(
        (row for row in city_reports if str(row.get("city_id")) == city_id_text),
        {},
    )
    buy_ready = False
    available = (ctx.info.get("available_actions") or {}).get("city", {}) or {}
    if isinstance(available, Mapping):
        for actor_id, actions in available.items():
            if str(actor_id) != city_id_text or not isinstance(actions, Mapping):
                continue
            buy_ready = any(
                ok and "buy production" in str(name).lower().replace("_", " ")
                for name, ok in actions.items()
            )
            break
    return {
        "active": True,
        "city_id": city_id_text,
        "queue_turn": queue_turn,
        "queue_age_turns": queue_age,
        "slow_queue": slow_queue,
        "buy_ready": buy_ready,
        "size": city_report.get("size"),
        "food_surplus": city_report.get("food_surplus"),
        "advisor_interpretation": (
            "completion_buy_surface_available"
            if buy_ready
            else "queued_settler_needs_growth_or_production"
        ),
    }


def _city_options(ctx: RoleContext, city_id: Any) -> List[str]:
    city_actions = ((ctx.info.get("available_actions") or {}).get("city", {}) or {})
    actions = city_actions.get(city_id)
    if actions is None:
        actions = city_actions.get(str(city_id), {})
    if not isinstance(actions, Mapping):
        return []
    return [
        str(name)
        for name, ok in actions.items()
        if ok
    ]


def _city_size(city: Mapping[str, Any]) -> float:
    return _float(
        city.get("size", city.get("population", city.get("pop_size", 1))),
        1.0,
    )


def _city_food_surplus(city: Mapping[str, Any]) -> Optional[float]:
    for key in ("food_surplus", "surplus_food", "food_delta", "food_balance"):
        if key in city:
            return _float(city.get(key), 0.0)
    produced = None
    consumed = None
    for key in ("food_prod", "food_production", "food_output"):
        if key in city:
            produced = _float(city.get(key), 0.0)
            break
    for key in ("food_upkeep", "food_consumption", "food_used"):
        if key in city:
            consumed = _float(city.get(key), 0.0)
            break
    if produced is not None and consumed is not None:
        return produced - consumed
    return None


def _city_unrest_score(city: Mapping[str, Any]) -> float:
    unhappy = 0.0
    for key in ("angry", "angry_citizens", "unhappy", "unhappy_citizens"):
        unhappy = max(unhappy, _float(city.get(key, 0.0), 0.0))
    if any(_truthy(city.get(key)) for key in ("disorder", "civil_disorder", "unrest")):
        return 1.0
    size = max(1.0, _city_size(city))
    return min(1.0, unhappy / size)


def _city_disease_risk(city: Mapping[str, Any]) -> float:
    risk = 0.0
    for key, value in city.items():
        text = str(key).lower()
        if not any(word in text for word in ("disease", "illness", "plague", "pollution")):
            continue
        if _truthy(value):
            risk = max(risk, 1.0 if isinstance(value, bool) else min(1.0, _float(value, 1.0)))
    return risk


def _city_health_options(options: List[str],
                         *,
                         size: float,
                         food_surplus: Optional[float],
                         unrest: float,
                         disease: float,
                         blocked_growth: Optional[List[str]] = None) -> List[str]:
    lowered = {option.lower().replace("_", " "): option for option in options}
    out: List[str] = []

    def add_if_available(label: str, keywords: Iterable[str]) -> None:
        for action_text, original in lowered.items():
            if all(word in action_text for word in keywords):
                out.append(label)
                return

    if food_surplus is not None and food_surplus < 0:
        add_if_available("food_storage", ("granary",))
        add_if_available("reduce_growth_pressure_with_settler", ("settler",))
        add_if_available("reduce_growth_pressure_with_worker", ("worker",))
    if unrest >= 0.25:
        add_if_available("happiness_building", ("temple",))
        add_if_available("trade_happiness_economy", ("marketplace",))
    if disease >= 0.25:
        add_if_available("sanitation_or_aqueduct", ("aqueduct",))
        add_if_available("sanitation_or_sewer", ("sewer",))
    if size >= 3:
        add_if_available("convert_population_to_expansion", ("settler",))
        add_if_available("convert_population_to_labor", ("worker",))
    if blocked_growth:
        out.append("grow_to_size_two_before_population_cost_output")
        add_if_available("growth_buffer", ("granary",))
        add_if_available("low_commitment_defender", ("warrior",))
    if not out:
        add_if_available("growth_buffer", ("granary",))
    return _dedupe(out)[:6]


def _population_blocked_growth_options(options: List[str], size: float) -> List[str]:
    if size > 1:
        return []
    blocked: List[str] = []
    for option in options:
        text = str(option).lower().replace("_", " ")
        if "produce settlers" in text or "produce workers" in text:
            blocked.append(str(option))
    return blocked


def _territory_work_orders(*,
                           posture: str,
                           city_count: int,
                           target_city_floor: int,
                           road_actions: int,
                           food_actions: int,
                           mine_actions: int,
                           scout_actions: int,
                           unknown_tiles: int,
                           city_health_status: str,
                           threat: float) -> List[Dict[str, Any]]:
    orders: List[Dict[str, Any]] = []

    def add(order: str, priority: float, reason: str) -> None:
        orders.append({
            "order": order,
            "priority": round(max(0.0, min(1.0, priority)), 4),
            "reason": reason,
        })

    if posture == "settle_frontier_now":
        add("convert_legal_settler_surface_into_city", 0.90, "settlement action exists now")
    if posture == "create_settler_surface" or city_count < target_city_floor:
        add(
            "ask_governor_for_settler_worker_output",
            0.82,
            "empire has not reached target city-count floor",
        )
    if road_actions:
        add("connect_city_network", 0.68, "road actions are available")
    if food_actions or city_health_status in {"watch", "critical"}:
        add("improve_food_and_growth_tiles", 0.64, "food/health pressure or irrigation surface exists")
    if mine_actions:
        add("improve_shield_tiles", 0.52, "mine actions are available")
    if scout_actions and unknown_tiles:
        add("reveal_frontier_information", 0.45, "movement/scouting surface can reduce map uncertainty")
    if threat >= 0.45:
        add("keep_routes_defensible", 0.55 + 0.20 * threat, "route risk is coupled to enemy pressure")
    return sorted(orders, key=lambda row: row["priority"], reverse=True)[:8]


def _abstract_agenda_forecasts(ctx: RoleContext,
                               *,
                               horizon: int,
                               rollouts_per_action: int) -> List[Dict[str, Any]]:
    goals = ctx.blackboard.goals.normalized()
    fronts = ctx.blackboard.fronts or {}
    available = ctx.info.get("available_actions") or {}
    unit_actions = (available.get("unit") or {})
    cities = _own_city_records(ctx)
    obs = ctx.observation if isinstance(ctx.observation, dict) else {}
    state = {
        "cities": float(len(cities)),
        "units": float(len(obs.get("unit", {}) or {})),
        "threat": _float(fronts.get("max_threat", 0.0), 0.0),
        "science": goals.tech_weight,
        "infrastructure": 0.25,
        "settler_surface": 1.0 if _count_matching_actions(unit_actions, ("build city", "found city")) else 0.0,
        "worker_surface": 1.0 if _count_matching_actions(unit_actions, ("road", "irrigation", "mine", "cultivate")) else 0.0,
        "tech_surface": 1.0 if available.get("tech") else 0.0,
        "diplomacy_surface": 1.0 if (available.get("dipl") or available.get("player")) else 0.0,
    }
    actions = ("expand", "grow_city_output", "improve_territory", "defend", "research", "diplomacy")
    rows: List[Dict[str, Any]] = []
    for first_action in actions:
        values: List[float] = []
        best_line: List[str] = []
        for rollout_id in range(rollouts_per_action):
            sim = dict(state)
            line = [first_action]
            for depth in range(horizon):
                action = first_action if depth == 0 else _abstract_rollout_policy(sim, goals, actions, rollout_id + depth)
                if depth:
                    line.append(action)
                sim = _apply_abstract_action(sim, action)
            value = _abstract_state_value(sim, goals)
            values.append(value)
            if not best_line or value >= max(values):
                best_line = line
        mean_value = sum(values) / max(1, len(values))
        rows.append({
            "action": first_action,
            "visits": rollouts_per_action,
            "value": round(mean_value, 4),
            "best_line": best_line[:horizon],
            "reason": _rollout_reason(first_action, state),
        })
    rows.sort(key=lambda row: row["value"], reverse=True)
    return rows


def _abstract_rollout_policy(sim: Mapping[str, float],
                             goals: Any,
                             actions: Iterable[str],
                             offset: int) -> str:
    priorities = {
        "expand": goals.expansion_weight + 0.30 * sim.get("settler_surface", 0.0) - 0.18 * sim.get("threat", 0.0),
        "grow_city_output": goals.expansion_weight + 0.12 * max(0.0, 3.0 - sim.get("cities", 0.0)),
        "improve_territory": 0.35 + 0.25 * sim.get("worker_surface", 0.0),
        "defend": goals.military_weight + 0.55 * sim.get("threat", 0.0),
        "research": goals.tech_weight + 0.12 * max(0.0, sim.get("cities", 0.0) - 1.0),
        "diplomacy": goals.diplomacy_weight + 0.20 * sim.get("diplomacy_surface", 0.0),
    }
    ordered = sorted(actions, key=lambda name: priorities.get(name, 0.0), reverse=True)
    if not ordered:
        return "improve_territory"
    return ordered[offset % min(3, len(ordered))]


def _apply_abstract_action(sim: Mapping[str, float], action: str) -> Dict[str, float]:
    out = dict(sim)
    if action == "expand":
        out["cities"] += 0.38 if out.get("settler_surface", 0.0) else 0.08
        out["settler_surface"] = max(0.0, out.get("settler_surface", 0.0) - 0.45)
        out["threat"] += 0.04
    elif action == "grow_city_output":
        out["settler_surface"] = min(1.0, out.get("settler_surface", 0.0) + 0.22)
        out["worker_surface"] = min(1.0, out.get("worker_surface", 0.0) + 0.12)
    elif action == "improve_territory":
        out["infrastructure"] = min(1.5, out.get("infrastructure", 0.0) + (0.20 if out.get("worker_surface", 0.0) else 0.08))
        out["science"] = min(1.0, out.get("science", 0.0) + 0.03)
    elif action == "defend":
        out["units"] += 0.18
        out["threat"] = max(0.0, out.get("threat", 0.0) - 0.10)
    elif action == "research":
        out["science"] = min(1.0, out.get("science", 0.0) + (0.12 if out.get("tech_surface", 0.0) else 0.05))
    elif action == "diplomacy":
        out["threat"] = max(0.0, out.get("threat", 0.0) - (0.08 if out.get("diplomacy_surface", 0.0) else 0.02))
    return out


def _abstract_state_value(sim: Mapping[str, float], goals: Any) -> float:
    expansion_value = goals.expansion_weight * (1.6 * sim.get("cities", 0.0) + 0.5 * sim.get("settler_surface", 0.0))
    military_value = goals.military_weight * (0.8 * sim.get("units", 0.0) - 1.2 * sim.get("threat", 0.0))
    tech_value = goals.tech_weight * (1.1 * sim.get("science", 0.0) + 0.5 * sim.get("infrastructure", 0.0))
    diplomacy_value = goals.diplomacy_weight * (0.6 * max(0.0, 1.0 - sim.get("threat", 0.0)))
    survival_penalty = 1.8 * max(0.0, sim.get("threat", 0.0) - 0.75)
    return expansion_value + military_value + tech_value + diplomacy_value - survival_penalty


def _rollout_reason(action: str, state: Mapping[str, float]) -> str:
    if action == "expand":
        return "tests whether present or future settler surface beats consolidation"
    if action == "grow_city_output":
        return "tests whether city production should create future settler/worker surfaces"
    if action == "improve_territory":
        return "tests whether worker/road improvements compound faster than new expansion"
    if action == "defend":
        return "tests whether reducing threat protects expansion value"
    if action == "research":
        return "tests whether current city base can compound through tech"
    if action == "diplomacy":
        return "tests whether legal contact can reduce threat without military cost"
    return f"abstract state start={dict(state)}"


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "none", "no"}
    return bool(value)


ADVISOR_SUBAGENTS: Dict[str, Type[BaseRole]] = {
    ThreatMapAdvisor.name: ThreatMapAdvisor,
    CityPlanAdvisor.name: CityPlanAdvisor,
    InteractionBudgetAdvisor.name: InteractionBudgetAdvisor,
    SettlementAdvisor.name: SettlementAdvisor,
    MechanicsTutorAdvisor.name: MechanicsTutorAdvisor,
    PublicMoodAdvisor.name: PublicMoodAdvisor,
    AmbitionBrokerAdvisor.name: AmbitionBrokerAdvisor,
    SuccessionCouncilAdvisor.name: SuccessionCouncilAdvisor,
    StrategyTutorAdvisor.name: StrategyTutorAdvisor,
    DefenseAdvisor.name: DefenseAdvisor,
    DiplomacyReviewAdvisor.name: DiplomacyReviewAdvisor,
    CartographerLogisticsAdvisor.name: CartographerLogisticsAdvisor,
    CityHealthMonitorAdvisor.name: CityHealthMonitorAdvisor,
    TerritoryManagerAdvisor.name: TerritoryManagerAdvisor,
    IntelligenceDirectorAdvisor.name: IntelligenceDirectorAdvisor,
    VerificationAuditorAdvisor.name: VerificationAuditorAdvisor,
    MCTSRolloutPlannerAdvisor.name: MCTSRolloutPlannerAdvisor,
    WarGamesCouncilAdvisor.name: WarGamesCouncilAdvisor,
    HistorianArchivistAdvisor.name: HistorianArchivistAdvisor,
    TrainingDirectorAdvisor.name: TrainingDirectorAdvisor,
    ResearchAdvisor.name: ResearchAdvisor,
    EconomyPlanningAdvisor.name: EconomyPlanningAdvisor,
}


def call_advisor_subagent(ctx: RoleContext,
                          name: str,
                          caller: str,
                          payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cls = ADVISOR_SUBAGENTS[name]
    advisor = cls()
    report_fn = getattr(advisor, "report")
    ctx.blackboard.bump(f"subagent.call.{caller}.{name}")
    ctx.blackboard.record_coordination(
        "subagent_call",
        {"caller": caller, "agent": name, "payload": dict(payload or {})},
    )
    return report_fn(ctx, caller=caller, payload=payload or {})


def _action_economy_plan(ctx: RoleContext, max_threat: float) -> Dict[str, Any]:
    """Publish turn-level action budgeting, not an executable action script."""

    bb = ctx.blackboard
    if isinstance(ctx.info.get("extracted_freeciv"), Mapping):
        return _normal_action_economy_plan(
            ctx,
            reason="offline extracted replay should validate legal surfaces directly",
        )
    goals = bb.goals.normalized()
    frame = bb.environment_frame if isinstance(bb.environment_frame, Mapping) else {}
    facts = frame.get("facts") if isinstance(frame.get("facts"), Mapping) else {}
    pressures = frame.get("pressures") if isinstance(frame.get("pressures"), Mapping) else {}
    affordances = frame.get("affordances") if isinstance(frame.get("affordances"), Mapping) else {}
    available = ctx.info.get("available_actions") or {}
    unit_actions = available.get("unit", {}) or {}
    city_actions = available.get("city", {}) or {}

    city_count = _fresh_city_count(ctx, facts)
    target_city_floor = _safe_int(facts.get("target_city_floor"), None)
    if target_city_floor is None and goals.expansion_weight >= 0.45 and city_count is not None:
        target_city_floor = max(4, city_count + 1)
    expansion_pressure = max(
        goals.expansion_weight,
        _float(pressures.get("expansion", 0.0), 0.0),
    )
    settlement_action_count = _count_matching_actions(unit_actions, ("build city",))
    projected_city_count = (
        city_count + settlement_action_count if city_count is not None else None
    )
    worker_action_count = _count_matching_actions(
        unit_actions,
        ("build road", "irrigation", "mine", "cultivate", "plant"),
    )
    movement_action_count = _count_matching_actions(unit_actions, ("move", "goto", "explore"))
    city_production_actions = _count_matching_actions(city_actions, ("produce", "build"))
    city_buy_actions = _count_matching_actions(city_actions, ("buy production",))
    city_output_actions = city_production_actions + city_buy_actions
    live_city_output_surface = city_output_actions > 0
    can_choose_production = bool(affordances.get("can_choose_production")) or live_city_output_surface
    territory = bb.territory_plan if isinstance(bb.territory_plan, Mapping) else {}
    logistics = bb.logistics_plan if isinstance(bb.logistics_plan, Mapping) else {}
    rollout = bb.rollout_plan if isinstance(bb.rollout_plan, Mapping) else {}
    territory_posture = str(territory.get("posture") or "")
    logistics_priority = str(logistics.get("priority") or "")
    rollout_best = str(rollout.get("best_action") or "")
    settlement_task_priority = _max_task_priority(bb, "engineer", "settlement_executor")

    has_expansion_surface = (
        settlement_action_count > 0
        or city_output_actions > 0
        or (city_count is not None and city_count >= 1)
    )
    active_expansion = (
        has_expansion_surface
        and city_count is not None
        and target_city_floor is not None
        and city_count < target_city_floor
        and expansion_pressure >= 0.35
    )
    settlement_pressure = max(
        0.0,
        0.86 if settlement_action_count > 0 else 0.0,
        0.82 if territory_posture in {"settle_frontier_now", "create_settler_surface"} else 0.0,
        0.78 if logistics_priority in {"settle_now", "produce_or_route_settlers"} else 0.0,
        0.76 if rollout_best in {"expand", "grow_city_output"} else 0.0,
        settlement_task_priority,
    )
    output_wait_pressure = 0.0
    if active_expansion and city_count is not None and city_count >= 3:
        output_wait_pressure = 0.84
        if live_city_output_surface:
            output_wait_pressure = 0.90
    if active_expansion and settlement_pressure >= 0.75 and not can_choose_production:
        output_wait_pressure = max(output_wait_pressure, 0.80)

    pressure = 0.0
    mode = "normal"
    reason = "no action-economy constraint"
    unit_micro_budget = 99
    preferred_ctrl_types = ["unit", "city", "tech", "gov", "dipl", "player"]
    defer_agents: List[str] = []
    exempt_agents = [
        "settlement_executor",
        "field_defense_executor",
    ]
    if max_threat >= 0.65:
        mode = "defense_override"
        reason = "visible threat keeps non-military action budget open"
        pressure = max_threat
    elif active_expansion and max(settlement_pressure, output_wait_pressure) >= 0.75:
        pressure = max(settlement_pressure, output_wait_pressure)
        mode = "expansion_output_bottleneck"
        reason = (
            "city growth target is unmet; spend live steps only on settlement "
            "or city-output decisions until the bottleneck clears"
        )
        unit_micro_budget = 0
        preferred_ctrl_types = ["city", "unit"]
        waiting_on_city_queue = (
            not live_city_output_surface
            and settlement_action_count <= 0
            and worker_action_count > 0
        )
        if waiting_on_city_queue:
            reason = (
                "city growth target is unmet but no live city/settlement output "
                "surface exists; preserve queues and allow worker infrastructure"
            )
            defer_agents = ["recon_executor"]
        else:
            defer_agents = [
                "worker_infrastructure_executor",
                "recon_executor",
            ]

    return {
        "kind": "civteam.action_economy_plan.v1",
        "mode": mode,
        "unit_micro_budget": unit_micro_budget,
        "defer_engineer_tensor_agents": defer_agents,
        "exempt_engineer_tensor_agents": exempt_agents,
        "preferred_ctrl_types": preferred_ctrl_types,
        "pressure": round(float(pressure), 4),
        "reason": reason,
        "ttl_turn": _safe_int(ctx.info.get("turn"), bb.turn) or bb.turn,
        "evidence": {
            "city_count": city_count,
            "target_city_floor": target_city_floor,
            "projected_city_count": projected_city_count,
            "expansion_pressure": round(float(expansion_pressure), 4),
            "max_threat": round(float(max_threat), 4),
            "settlement_action_count": settlement_action_count,
            "worker_action_count": worker_action_count,
            "movement_action_count": movement_action_count,
            "city_production_action_count": city_production_actions,
            "city_buy_action_count": city_buy_actions,
            "city_output_action_count": city_output_actions,
            "can_choose_production": can_choose_production,
            "live_city_output_surface": live_city_output_surface,
            "city_output_queue_wait": (
                active_expansion
                and not live_city_output_surface
                and settlement_action_count <= 0
            ),
            "territory_posture": territory_posture,
            "logistics_priority": logistics_priority,
            "rollout_best_action": rollout_best,
            "settlement_task_priority": round(float(settlement_task_priority), 4),
        },
    }


def _normal_action_economy_plan(ctx: RoleContext, reason: str) -> Dict[str, Any]:
    return {
        "kind": "civteam.action_economy_plan.v1",
        "mode": "normal",
        "unit_micro_budget": 99,
        "defer_engineer_tensor_agents": [],
        "exempt_engineer_tensor_agents": [
            "settlement_executor",
            "field_defense_executor",
        ],
        "preferred_ctrl_types": ["unit", "city", "tech", "gov", "dipl", "player"],
        "pressure": 0.0,
        "reason": reason,
        "ttl_turn": _safe_int(ctx.info.get("turn"), ctx.blackboard.turn) or ctx.blackboard.turn,
        "evidence": {"extracted_freeciv": bool(ctx.info.get("extracted_freeciv"))},
    }


def _fresh_city_count(ctx: RoleContext, facts: Mapping[str, Any]) -> Optional[int]:
    values = [_safe_int(facts.get("cities"), None)]
    values.append(len(_own_city_records(ctx)))
    for state_name in ("territory_plan", "city_health_plan", "logistics_plan"):
        state = getattr(ctx.blackboard, state_name, {}) or {}
        if isinstance(state, Mapping):
            values.append(_safe_int(state.get("city_count"), None))
    if isinstance(ctx.blackboard.city_plans, Mapping) and ctx.blackboard.city_plans:
        values.append(len(ctx.blackboard.city_plans))
    valid = [value for value in values if value is not None]
    return max(valid) if valid else None


def _target_city_floor(ctx: RoleContext, city_count: int, goals: Any) -> int:
    frame = ctx.blackboard.environment_frame if isinstance(ctx.blackboard.environment_frame, Mapping) else {}
    facts = frame.get("facts") if isinstance(frame.get("facts"), Mapping) else {}
    target = _safe_int(facts.get("target_city_floor"), None)
    if target is not None:
        return max(int(target), city_count)
    action_plan = getattr(ctx.blackboard, "action_economy_plan", {}) or {}
    if isinstance(action_plan, Mapping):
        evidence = action_plan.get("evidence") if isinstance(action_plan.get("evidence"), Mapping) else {}
        target = _safe_int(evidence.get("target_city_floor"), None)
        if target is not None:
            return max(int(target), city_count)
    if _float(getattr(goals, "expansion_weight", 0.0), 0.0) >= 0.35:
        return max(3, city_count)
    return max(2, city_count)


def _max_task_priority(blackboard: Any, role: str, tensor_agent: str) -> float:
    board = getattr(blackboard, "tensor_task_board", {}) or {}
    tasks = board.get("tasks") if isinstance(board, Mapping) else []
    values: List[float] = []
    for task in tasks or []:
        if not isinstance(task, Mapping):
            continue
        if str(task.get("role") or "") != role:
            continue
        if str(task.get("tensor_agent") or "") != tensor_agent:
            continue
        values.append(_float(task.get("priority", 0.0), 0.0))
    return max(values, default=0.0)


def _publish(ctx: RoleContext,
             name: str,
             purpose: str,
             report: Dict[str, Any],
             caller: str,
             payload: Optional[Dict[str, Any]]) -> None:
    ctx.blackboard.record_subagent_report(
        agent_name=name,
        purpose=purpose,
        report=report,
        caller=caller,
        inputs={
            "goal": ctx.blackboard.goals.as_dict(),
            "payload": dict(payload or {}),
        },
    )


def _own_player_record(ctx: RoleContext, obs: Mapping[str, Any]) -> Dict[str, Any]:
    own_player_id = ctx.info.get("my_player_id", ctx.blackboard.civ_id)
    players = obs.get("player", {}) if isinstance(obs, dict) else {}
    if own_player_id in players and isinstance(players[own_player_id], dict):
        return dict(players[own_player_id])
    own_key = str(own_player_id)
    if own_key in players and isinstance(players[own_key], dict):
        return dict(players[own_key])
    return {}


def _report_data(ctx: RoleContext, name: str) -> Dict[str, Any]:
    record = (ctx.blackboard.subagent_reports or {}).get(name) or {}
    report = record.get("report") if isinstance(record, dict) else None
    return dict(report) if isinstance(report, dict) else {}


def _own_city_records(ctx: RoleContext) -> Dict[Any, Dict[str, Any]]:
    own_player_id = ctx.info.get("my_player_id", ctx.blackboard.civ_id)
    records: Dict[Any, Dict[str, Any]] = {}
    obs = ctx.observation if isinstance(ctx.observation, dict) else {}
    for city_id, city in (obs.get("city", {}) or {}).items():
        if isinstance(city, dict) and _is_own(city, own_player_id):
            records[city_id] = dict(city)
    for city_id, city in (obs.get("own_city", {}) or {}).items():
        if isinstance(city, dict):
            records.setdefault(city_id, dict(city))
    for city_id in ((ctx.info.get("available_actions") or {}).get("city", {}) or {}):
        records.setdefault(city_id, {})
    return records


def _is_own(record: Mapping[str, Any], own_player_id: Any) -> bool:
    if own_player_id is None:
        return True
    owner = record.get("owner", record.get("player_id"))
    return owner is None or str(owner) == str(own_player_id)


def _attr(obj: Any, key: str, default: Any) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: Optional[Any]) -> Optional[Any]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _counts(values) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for value in values:
        key = str(value)
        out[key] = out.get(key, 0) + 1
    return out


def _dedupe(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        text = str(value)
        if text and text not in out:
            out.append(text)
    return out


def _count_matching_actions(actor_actions: Mapping[Any, Any],
                            needles: Iterable[str]) -> int:
    words = tuple(str(word).lower() for word in needles)
    count = 0
    for actions in (actor_actions or {}).values():
        if not isinstance(actions, Mapping):
            continue
        names = [
            str(name).lower().replace("_", " ")
            for name, ok in actions.items()
            if ok
        ]
        if any(any(word in name for word in words) for name in names):
            count += 1
    return count


def _map_visibility_counts(map_state: Mapping[str, Any]) -> tuple[int, int, int]:
    values = list(_flatten_values(map_state.get("status")))
    if not values:
        return 0, 0, 0
    known = 0
    seen = 0
    unknown = 0
    for value in values:
        try:
            numeric = int(value)
        except (TypeError, ValueError):
            text = str(value).lower()
            if "unknown" in text:
                unknown += 1
            elif "seen" in text:
                seen += 1
                known += 1
            elif "known" in text:
                known += 1
            continue
        if numeric <= 0:
            unknown += 1
        else:
            known += 1
            if numeric >= 2:
                seen += 1
    return known, seen, unknown


def _flatten_values(value: Any) -> Iterable[Any]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [item for sub in value.values() for item in _flatten_values(sub)]
    if isinstance(value, (str, bytes)):
        return [value]
    if hasattr(value, "ravel"):
        try:
            return list(value.ravel())
        except Exception:
            pass
    if isinstance(value, Iterable):
        out: List[Any] = []
        for item in value:
            out.extend(_flatten_values(item))
        return out
    return [value]


def _player_records(obs: Mapping[str, Any]) -> Dict[Any, Dict[str, Any]]:
    players: Dict[Any, Dict[str, Any]] = {}
    for key in ("player", "players", "others_player"):
        records = obs.get(key, {}) if isinstance(obs, Mapping) else {}
        if not isinstance(records, Mapping):
            continue
        for player_id, record in records.items():
            if isinstance(record, Mapping):
                players[player_id] = dict(record)
    return players


def _visible_count_by_owner(obs: Mapping[str, Any],
                            keys: Iterable[str],
                            own_player_id: Any) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for key in keys:
        records = obs.get(key, {}) if isinstance(obs, Mapping) else {}
        if not isinstance(records, Mapping):
            continue
        for record in records.values():
            if not isinstance(record, Mapping):
                continue
            owner = record.get("owner", record.get("player_id", record.get("owner_id")))
            if owner is None or str(owner) == str(own_player_id):
                continue
            text = str(owner)
            counts[text] = counts.get(text, 0) + 1
    return counts


def _rival_posture(threat: float,
                   trust: float,
                   stance: str,
                   visible_city_count: int,
                   visible_unit_count: int,
                   love: float) -> str:
    if stance == "hostile" or threat >= 0.70 or love < -20:
        return "hostile_or_coercive"
    if visible_unit_count >= max(2, visible_city_count * 2) and threat >= 0.45:
        return "military_pressure"
    if visible_city_count >= 3 and threat < 0.55:
        return "expansion_competitor"
    if trust >= 0.65 and threat < 0.35:
        return "cooperation_candidate"
    return "uncertain_mixed_motive"


def _negotiation_posture(beliefs: List[Dict[str, Any]]) -> str:
    if not beliefs:
        return "gather_contact_information"
    top = beliefs[0]
    if top["threat"] >= 0.70:
        return "deterrence_first"
    if top["trust"] >= 0.65 and top["uncertainty"] <= 0.45:
        return "reciprocal_cooperation"
    if top["uncertainty"] >= 0.65:
        return "seek_embassy_or_information"
    return "guarded_bargaining"


def _metric_prefix_total(metrics: Mapping[str, Any],
                         keys: Iterable[str]) -> float:
    total = 0.0
    for key in keys:
        total += _float(metrics.get(key, 0.0), 0.0)
    return total


def _diplomacy_review_severity(kind: str, relation: Optional[Any],
                               grounded: bool) -> float:
    if relation is None:
        return 0.25 if kind == "aggression" else 0.10
    threat = _float(_attr(relation, "threat", 0.0), 0.0)
    trust = _float(_attr(relation, "trust", 0.5), 0.5)
    stance = str(_attr(relation, "stance", "unknown"))
    if not grounded:
        base = 0.55
        if stance == "hostile":
            base += 0.20
        if kind in {"concession", "aggression"}:
            base += 0.15
        return min(1.0, base + max(0.0, threat - trust) * 0.20)
    if stance == "hostile" and kind in {"deescalation", "defensive"}:
        return 0.35
    if kind == "cooperation" and trust < 0.45:
        return 0.40
    return 0.15
