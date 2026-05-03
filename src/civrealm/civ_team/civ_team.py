"""CivTeam: env-facing BaseAgent that wraps the whole role team."""
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from civrealm.agents.base_agent import BaseAgent
from civrealm.freeciv.utils.freeciv_logging import fc_logger

from civrealm.civ_team.arbiter import Arbiter
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.coordinator import Coordinator
from civrealm.civ_team.foreign_relations import update_foreign_relations
from civrealm.civ_team.architecture.information_flow import publish_blackboard_state
from civrealm.civ_team.architecture.ownership import ownership_snapshot
from civrealm.civ_team.architecture.source_governance import SourceGovernance
from civrealm.civ_team.roles import (
    BaseRole, StrategistRole, DiplomatRole, MilitaryRole,
    EngineerRole, GovernorRole, ScienceRole, EconomyRole, UtilityRole,
    ThreatMapAdvisor, CityPlanAdvisor, InteractionBudgetAdvisor,
    SettlementAdvisor, MechanicsTutorAdvisor, PublicMoodAdvisor,
    AmbitionBrokerAdvisor, SuccessionCouncilAdvisor, StrategyTutorAdvisor,
    DefenseAdvisor,
    DiplomacyReviewAdvisor, CartographerLogisticsAdvisor,
    CityHealthMonitorAdvisor, TerritoryManagerAdvisor,
    IntelligenceDirectorAdvisor, VerificationAuditorAdvisor,
    MCTSRolloutPlannerAdvisor, WarGamesCouncilAdvisor,
    HistorianArchivistAdvisor, TrainingDirectorAdvisor,
    ResearchAdvisor, EconomyPlanningAdvisor,
)
from civrealm.civ_team.runtime.domain_model.state_summary import legal_action_names
from civrealm.civ_team.strategy.early_game import record_current_opening_outcome
from civrealm.civ_team.strategy.emergent import record_current_strategy_outcome


class CivTeam(BaseAgent):
    """Drop-in BaseAgent controlling one civ with a full role team."""

    def __init__(self,
                 strategist_llm=None,
                 diplomat_llm=None,
                 science_llm=None,
                 military_policy=None,
                 engineer_policy=None,
                 governor_policy=None,
                 arbiter: Optional[Arbiter] = None,
                 critic=None,
                 critic_gap_threshold: float = 0.25,
                 strategist_replan_every: int = 5,
                 civ_id: Optional[int] = None,
                 allowed_action_sources: Optional[Iterable[str]] = None,
                 source_policy: str = "bootstrap",
                 extra_roles: Optional[List[BaseRole]] = None):
        super().__init__()
        self.blackboard = TeamBlackboard(civ_id=civ_id)
        self.allowed_action_sources: Optional[Set[str]] = (
            {str(source) for source in allowed_action_sources}
            if allowed_action_sources is not None else None
        )
        self.source_governance = SourceGovernance(mode=source_policy)
        self.strategist = StrategistRole(
            llm=strategist_llm, replan_every=strategist_replan_every)
        # Specialists first (higher priority); utility last catches leftovers.
        self.roles: List[BaseRole] = [
            self.strategist,
            ThreatMapAdvisor(),
            SettlementAdvisor(),
            CartographerLogisticsAdvisor(),
            CityHealthMonitorAdvisor(),
            TerritoryManagerAdvisor(),
            MechanicsTutorAdvisor(),
            PublicMoodAdvisor(),
            AmbitionBrokerAdvisor(),
            SuccessionCouncilAdvisor(),
            StrategyTutorAdvisor(),
            DefenseAdvisor(),
            DiplomacyReviewAdvisor(),
            IntelligenceDirectorAdvisor(),
            VerificationAuditorAdvisor(),
            MCTSRolloutPlannerAdvisor(),
            WarGamesCouncilAdvisor(),
            HistorianArchivistAdvisor(),
            TrainingDirectorAdvisor(),
            ResearchAdvisor(),
            EconomyPlanningAdvisor(),
            CityPlanAdvisor(),
            InteractionBudgetAdvisor(),
            DiplomatRole(llm=diplomat_llm),
            MilitaryRole(policy=military_policy),
            EngineerRole(policy=engineer_policy),
            GovernorRole(policy=governor_policy),
            ScienceRole(llm=science_llm),
            EconomyRole(),
        ]
        if extra_roles:
            self.roles.extend(extra_roles)
        self.roles.append(UtilityRole())
        self.coordinator = Coordinator(self.roles)
        self.arbiter = arbiter if arbiter is not None else Arbiter()
        self.critic = critic
        self.critic_gap_threshold = critic_gap_threshold
        self._last_deferred_unit_micro: Optional[Tuple[int, Any, str, str]] = None

    def act(self, observation: Any, info: Dict[str, Any]
            ) -> Optional[Tuple[str, int, str]]:
        self.blackboard.begin_turn(info.get("turn", self.blackboard.turn))
        update_foreign_relations(self.blackboard, info or {}, observation)
        publish_blackboard_state(
            self.blackboard.information_bus,
            self.blackboard,
            observation,
            info or {},
        )
        self.blackboard.record_handoff(
            "env",
            "coordinator",
            "observation",
            {
                "turn": self.blackboard.turn,
                "available_actions": (info or {}).get("available_actions", {}),
            },
            reason="new env decision surface",
            provenance=["CivTeam.act"],
        )
        self.blackboard.record_handoff(
            "strategist",
            "coordinator",
            "goal",
            {"goal": self.blackboard.goals.as_dict()},
            reason="current shared civilization command",
            provenance=["TeamBlackboard.goals"],
        )
        if not (info or {}).get("available_actions"):
            return None
        proposals = self.coordinator.gather(
            observation,
            info,
            self.blackboard,
            allowed_action_sources=self._role_level_allowed_sources(),
        )
        proposals = self._filter_proposals_by_source(proposals)
        if not proposals:
            fc_logger.debug("CivTeam: no proposal this step")
            return None
        self._maybe_apply_critic(proposals)
        choice = self.arbiter.pick(proposals, self.blackboard)
        if choice is None:
            return None
        if self._should_defer_low_value_unit_micro(choice):
            self.blackboard.bump("deferred.low_value_unit_micro")
            self._last_deferred_unit_micro = (
                self.blackboard.turn,
                choice.actor_id,
                choice.action_name,
                str(choice.extra.get("tensor_agent") or ""),
            )
            self.blackboard.record_coordination(
                "deferred.low_value_unit_micro",
                {
                    "role": choice.role_name,
                    "ctrl_type": choice.ctrl_type,
                    "actor_id": choice.actor_id,
                    "action_name": choice.action_name,
                    "tensor_agent": choice.extra.get("tensor_agent"),
                    "fusion_score": choice.extra.get("fusion_score"),
                    "action_economy_mode": (
                        self.blackboard.action_economy_plan or {}
                    ).get("mode"),
                    "action_economy_pressure": (
                        self.blackboard.action_economy_plan or {}
                    ).get("pressure"),
                    "blackboard_fourth_city_pressure": (
                        self._blackboard_fourth_city_output_pressure()
                    ),
                },
            )
            self.blackboard.log_event(
                f"T{self.blackboard.turn} deferred low-value unit micro "
                f"{choice.ctrl_type}:{choice.actor_id}:{choice.action_name}"
            )
            return None
        source = str(choice.extra.get("source", "unknown"))
        self.blackboard.bump(f"role_action.{choice.role_name}")
        self.blackboard.bump(f"source_action.{source}")
        legal_actions = self._legal_actions_for_choice(info, choice)
        self.blackboard.log_event(
            f"T{self.blackboard.turn} {choice.role_name}[{source}] -> "
            f"{choice.ctrl_type}:{choice.actor_id}:{choice.action_name}"
        )
        self.blackboard.record_interaction(
            role_name=choice.role_name,
            ctrl_type=choice.ctrl_type,
            actor_id=choice.actor_id,
            action_name=choice.action_name,
            source=source,
            score=choice.score,
            urgency=choice.urgency,
            proposal_count=len(proposals),
            reason=choice.reason,
            legal_actions=legal_actions,
            proposal_extra=choice.extra,
        )
        self.blackboard.remember_action(
            choice.ctrl_type, choice.actor_id, choice.action_name)
        return (choice.ctrl_type, choice.actor_id, choice.action_name)

    def _should_defer_low_value_unit_micro(self, choice) -> bool:
        if choice.role_name != "engineer" or choice.ctrl_type != "unit":
            return False
        extra = choice.extra or {}
        tensor_agent = str(extra.get("tensor_agent") or "")
        if tensor_agent == "settlement_executor":
            return False
        if self._deferred_engineer_choice_this_turn(choice, tensor_agent):
            return False
        if self._action_economy_defers_engineer_choice(choice, tensor_agent):
            return True
        fusion = extra.get("fusion") if isinstance(extra.get("fusion"), dict) else {}
        tags = fusion.get("tags") if isinstance(fusion.get("tags"), dict) else {}
        if tags.get("coordination_mode") not in {
            "engineer_deferred_to_city_output",
            "engineer_deferred_by_action_economy",
        }:
            return False
        try:
            fourth_city_pressure = float(
                tags.get("coordination_fourth_city_pressure", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            fourth_city_pressure = 0.0
        if fourth_city_pressure < 0.75:
            fourth_city_pressure = self._blackboard_fourth_city_output_pressure()
        if fourth_city_pressure < 0.75:
            return False
        try:
            fusion_score = float(extra.get("fusion_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            fusion_score = 0.0
        return fusion_score < 0.0

    def _deferred_engineer_choice_this_turn(self, choice, tensor_agent: str) -> bool:
        if self._last_deferred_unit_micro == (
            self.blackboard.turn,
            choice.actor_id,
            choice.action_name,
            tensor_agent,
        ):
            return True
        for row in reversed(self.blackboard.coordination_trace):
            if row.get("turn") != self.blackboard.turn:
                continue
            if row.get("kind") != "deferred.low_value_unit_micro":
                continue
            data = row.get("data") if isinstance(row.get("data"), Mapping) else {}
            if data.get("actor_id") != choice.actor_id:
                continue
            if data.get("action_name") != choice.action_name:
                continue
            if str(data.get("tensor_agent") or "") != tensor_agent:
                continue
            return True
        return False

    def _action_economy_defers_engineer_choice(self, choice, tensor_agent: str) -> bool:
        plan = self.blackboard.action_economy_plan or {}
        if not isinstance(plan, Mapping):
            return False
        exempt = {str(item) for item in plan.get("exempt_engineer_tensor_agents") or []}
        if tensor_agent in exempt:
            return False
        defer_agents = {
            str(item) for item in plan.get("defer_engineer_tensor_agents") or []
        }
        if defer_agents and tensor_agent not in defer_agents:
            return False
        try:
            pressure = float(plan.get("pressure", 0.0) or 0.0)
        except (TypeError, ValueError):
            pressure = 0.0
        if pressure < 0.75:
            return False
        try:
            budget = int(plan.get("unit_micro_budget", 99) or 0)
        except (TypeError, ValueError):
            budget = 99
        if self._engineer_micro_actions_this_turn() < budget:
            return False
        action_name = str(getattr(choice, "action_name", "") or "").lower()
        if "build city" in action_name:
            return False
        return True

    def _engineer_micro_actions_this_turn(self) -> int:
        count = 0
        for row in self.blackboard.interaction_trace:
            if row.get("turn") != self.blackboard.turn:
                continue
            if row.get("role") != "engineer":
                continue
            tensor_agent = str(row.get("tensor_agent") or "")
            if tensor_agent == "settlement_executor":
                continue
            count += 1
        return count

    def _blackboard_fourth_city_output_pressure(self) -> float:
        """Fallback pressure check when proposal fusion tags are incomplete.

        Live timeout diagnostics showed older proposal traces with negative
        engineer coordination scores but without the specific fourth-city tag.
        The authoritative current-turn facts live on the blackboard, so use
        them as a narrow second source before spending a live step on worker or
        recon micro while city output is the bottleneck.
        """
        frame = self.blackboard.environment_frame or {}
        if not isinstance(frame, Mapping):
            return 0.0
        facts = frame.get("facts") if isinstance(frame.get("facts"), Mapping) else {}
        pressures = frame.get("pressures") if isinstance(frame.get("pressures"), Mapping) else {}
        affordances = (
            frame.get("affordances") if isinstance(frame.get("affordances"), Mapping)
            else {}
        )
        directives = (
            frame.get("tensor_directives")
            if isinstance(frame.get("tensor_directives"), Mapping)
            else {}
        )
        cities = self._current_blackboard_city_count(facts)
        target = _safe_int(facts.get("target_city_floor"), None)
        expansion = _safe_float(pressures.get("expansion"), 0.0)
        action_plan = self.blackboard.action_economy_plan or {}
        evidence = (
            action_plan.get("evidence")
            if isinstance(action_plan, Mapping)
            and isinstance(action_plan.get("evidence"), Mapping)
            else {}
        )
        if evidence:
            city_actions = _safe_int(
                evidence.get("city_production_action_count"),
                0,
            ) or 0
            settlement_actions = _safe_int(
                evidence.get("settlement_action_count"),
                0,
            ) or 0
            if city_actions <= 0 and settlement_actions <= 0:
                return 0.0
        if cities is None or target is None:
            return 0.0
        if not (3 <= cities < target and expansion >= 0.35):
            return 0.0
        if not bool(affordances.get("can_choose_production")):
            return 0.0
        governor_directives = " ".join(
            str(item).lower() for item in directives.get("governor") or []
        )
        if "fourth" in governor_directives or "settler" in governor_directives:
            return 0.9
        return 0.78

    def _current_blackboard_city_count(self, facts: Mapping[str, Any]) -> Optional[int]:
        values = [_safe_int(facts.get("cities"), None)]
        for state_name in ("territory_plan", "city_health_plan", "logistics_plan"):
            state = getattr(self.blackboard, state_name, {}) or {}
            if isinstance(state, Mapping):
                values.append(_safe_int(state.get("city_count"), None))
        if isinstance(self.blackboard.city_plans, Mapping) and self.blackboard.city_plans:
            values.append(len(self.blackboard.city_plans))
        valid = [value for value in values if value is not None]
        return max(valid) if valid else None

    def _filter_proposals_by_source(self, proposals):
        return self.source_governance.filter(
            proposals,
            self.blackboard,
            allowed_sources=self.allowed_action_sources,
        )

    def _role_level_allowed_sources(self) -> Optional[Set[str]]:
        """Let roles suppress disallowed fallback proposals before arbitration."""
        if self.allowed_action_sources is not None:
            return set(self.allowed_action_sources)
        if self.source_governance.mode == "model_only":
            return {"llm", "tensor_policy"}
        return None

    @staticmethod
    def _legal_actions_for_choice(info: Dict[str, Any], choice) -> List[str]:
        try:
            return legal_action_names(info, choice.ctrl_type, choice.actor_id)
        except Exception:
            return []

    def _maybe_apply_critic(self, proposals) -> None:
        """Only invoke the LLM critic on tight calls; otherwise skip."""
        if self.critic is None or len(proposals) < 2:
            return
        prios = sorted(
            (self.arbiter.priority(p, self.blackboard) for p in proposals),
            reverse=True,
        )
        if prios[0] - prios[1] >= self.critic_gap_threshold:
            return
        try:
            adj = self.critic.adjust(proposals) or {}
        except Exception as exc:
            self.blackboard.log_event(f"critic failed: {exc!r}")
            return
        for p in proposals:
            if p.role_name in adj:
                p.score += float(adj[p.role_name])

    def observe_reward(self, reward: float, info: Optional[Dict[str, Any]] = None) -> None:
        """Feed post-step reward into low-compute strategic memory."""
        turn_value = None
        if isinstance(info, dict):
            try:
                turn_value = int(info.get("turn"))
            except (TypeError, ValueError):
                turn_value = None
        try:
            reward_value = float(reward)
        except (TypeError, ValueError):
            reward_value = 0.0
        self.blackboard.record_agent_outcome(reward_value, info or {})
        record_current_opening_outcome(self.blackboard, reward_value, turn=turn_value)
        record_current_strategy_outcome(self.blackboard, reward_value, turn=turn_value)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "turn": self.blackboard.turn,
            "goals": self.blackboard.goals.as_dict(),
            "last_strategist_turn": self.blackboard.last_strategist_turn,
            "events": list(self.blackboard.recent_events[-10:]),
            "trace": list(self.blackboard.interaction_trace[-10:]),
            "metrics": dict(self.blackboard.metrics),
            "foreign_relations": self.blackboard.foreign_relations_as_dict(),
            "fronts": dict(self.blackboard.fronts),
            "logistics_plan": dict(self.blackboard.logistics_plan or {}),
            "city_health_plan": dict(self.blackboard.city_health_plan or {}),
            "territory_plan": dict(self.blackboard.territory_plan or {}),
            "opponent_beliefs": dict(self.blackboard.opponent_beliefs or {}),
            "verification_audit": dict(self.blackboard.verification_audit or {}),
            "rollout_plan": dict(self.blackboard.rollout_plan or {}),
            "wargame_forecasts": dict(self.blackboard.wargame_forecasts or {}),
            "historical_doctrine": dict(self.blackboard.historical_doctrine or {}),
            "world_delta": dict(self.blackboard.world_delta or {}),
            "doctrine_journal": dict(self.blackboard.doctrine_journal or {}),
            "plan_ledger": dict(self.blackboard.plan_ledger or {}),
            "training_priorities": dict(self.blackboard.training_priorities or {}),
            "opening_plan": dict(self.blackboard.opening_plan or {}),
            "strategy_directive": dict(self.blackboard.strategy_directive or {}),
            "environment_frame": dict(self.blackboard.environment_frame or {}),
            "government_plan": dict(self.blackboard.government_plan or {}),
            "government_context_keys": sorted((self.blackboard.government_contexts or {}).keys()),
            "tensor_task_board": dict(self.blackboard.tensor_task_board or {}),
            "government_delegations": dict(self.blackboard.government_delegations or {}),
            "latent_requests": list(self.blackboard.latent_requests[-12:]),
            "review_decisions": list(self.blackboard.review_decisions[-12:]),
            "agent_states": self.blackboard.agent_state_snapshot(limit=24),
            "city_plans": {str(k): v for k, v in self.blackboard.city_plans.items()},
            "strategic_flags": dict(self.blackboard.strategic_flags),
            "action_economy_plan": dict(self.blackboard.action_economy_plan or {}),
            "subagent_reports": {
                k: v for k, v in self.blackboard.subagent_reports.items()
            },
            "ecosystem": self.blackboard.ecosystem.as_dict(),
            "council": list(self.blackboard.council_trace[-10:]),
            "handoffs": list(self.blackboard.handoff_trace[-10:]),
            "handoff_ledger": self.blackboard.handoff_snapshot(limit=64),
            "coordination": list(self.blackboard.coordination_trace[-10:]),
            "llm_outputs": list(self.blackboard.llm_outputs[-64:]),
            "memory": self.blackboard.memory_snapshot(limit=16),
            "learned_messages": self.blackboard.learned_message_snapshot(),
            "information_flow": self.blackboard.information_flow_snapshot(limit=16),
            "ownership_contract": ownership_snapshot(),
        }


def _safe_int(value: Any, default: Optional[int]) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
