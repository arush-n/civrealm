"""Agent and subagent design registry for CivTeam.

This is the architecture map for multiagent Freeciv control. It records which
agents are LLM brains, tensor executors, advisors, or system routers; which
Freeciv surfaces they touch; and whether Swarm-style tool/handoff orchestration
is appropriate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from civrealm.civ_team.government.cabinet import CABINET_DEPARTMENTS


ENV_CTRL_TYPES = ("unit", "city", "tech", "gov", "dipl", "player")
LLM_AGENT_TYPES = {"llm_brain", "llm_actor"}
TENSOR_AGENT_TYPES = {"tensor_executor"}
SYSTEM_AGENT_TYPES = {"system_router", "system_selector"}


@dataclass(frozen=True)
class AgentDesignSpec:
    name: str
    agent_type: str
    purpose: str
    freeciv_ctrl_types: Tuple[str, ...] = ()
    observation_keys: Tuple[str, ...] = ()
    reads: Tuple[str, ...] = ()
    writes: Tuple[str, ...] = ()
    handoff_sends: Tuple[str, ...] = ()
    handoff_receives: Tuple[str, ...] = ()
    swarm_mode: str = "none"
    tools: Tuple[str, ...] = ()
    subagents: Tuple[str, ...] = ()
    allowed_sources: Tuple[str, ...] = ()
    training_surface: str = ""
    effectiveness_test: str = ""
    local_state: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        for key, value in data.items():
            if isinstance(value, tuple):
                data[key] = list(value)
        return data


def _government_design_specs() -> Dict[str, AgentDesignSpec]:
    """Generate thematic cabinet specs from the runtime department registry."""

    specs = {
        "government_leader": AgentDesignSpec(
            name="government_leader",
            agent_type="system_router",
            purpose=(
                "President/dictator/leader that reads the shared state and "
                "chooses which cabinet departments and subdepartments are active."
            ),
            observation_keys=("player", "city", "unit", "others_player", "others_unit", "dipl"),
            reads=("env.state", "env.legal_actions", "env.explanation", "brain.goal", "memory"),
            writes=("government.plan", "government.context", "coordination", "memory.event"),
            handoff_sends=("government_call",),
            handoff_receives=("observation", "goal", "council.decision"),
            local_state=("context_digest", "departments", "phase_state_keys"),
            training_surface="No weights; audited routing policy over live traces and extracted scenarios.",
            effectiveness_test=(
                "Government plan is present in traces and selected departments "
                "match pressure/goal counterfactuals."
            ),
        )
    }
    for name, department in CABINET_DEPARTMENTS.items():
        specs[f"{name}_department"] = AgentDesignSpec(
            name=f"{name}_department",
            agent_type="system_router",
            purpose=f"Cabinet office for {department.theme}: {department.purpose}",
            reads=("government.plan", "government.context", "brain.goal", "env.explanation", "advisor.report"),
            writes=("government.call", "government.context", "coordination"),
            handoff_sends=department.subdepartments,
            handoff_receives=("government_call",),
            subagents=department.subdepartments,
            local_state=("context_digest", "departments", "phase_state_keys"),
            training_surface="No weights; validated by department selection and downstream handoff coverage.",
            effectiveness_test=(
                "Department is called only when its pressure domain or legal "
                "affordance is relevant, and its subdepartments produce reports."
            ),
        )
    return specs


AGENT_DESIGN_SPECS: Dict[str, AgentDesignSpec] = {
    "strategist": AgentDesignSpec(
        name="strategist",
        agent_type="llm_brain",
        purpose="Choose civilization-level goals, rivals, tech/build focus, and diplomatic stance.",
        observation_keys=("player", "city", "unit", "others_player", "others_unit", "dipl"),
        reads=("env.state", "env.delta", "env.explanation", "government.plan", "government.context", "foreign_relations", "fronts", "subagent_reports", "memory", "plan_ledger"),
        writes=("brain.goal", "brain.opening", "brain.directive", "doctrine_journal", "plan_ledger", "world_delta", "government.delegation", "memory.event"),
        local_state=("context_digest", "departments", "delegation", "memory_refs"),
        handoff_sends=("goal",),
        handoff_receives=("observation", "advisor_report"),
        swarm_mode="native_llm_swarm",
        tools=("state_summary", "environment_frame", "decision_context", "government_plan", "government_context", "tensor_task_board", "agent_state", "office_persona", "freeciv_manual", "world_delta", "doctrine_journal", "plan_ledger", "foreign_relations", "fronts", "border_pressure", "cities_at_risk", "logistics_plan", "city_health_plan", "territory_plan", "opponent_beliefs", "subagent_reports", "strategic_flags", "verification_audit", "rollout_plan", "wargame_forecasts", "historical_doctrine", "training_priorities", "early_game_plan", "strategy_directive", "recent_events", "agent_memory"),
        subagents=(
            "settlement_planner",
            "cartographer_logistics",
            "territory_manager",
            "city_health_monitor",
            "mechanics_tutor",
            "strategy_tutor",
            "public_mood",
            "ambition_broker",
            "succession_council",
            "intelligence_director",
            "verification_auditor",
            "mcts_rollout_planner",
            "war_games_council",
            "historian_archivist",
            "training_director",
            "defense_planner",
            "research_planner",
            "economy_planner",
        ),
        allowed_sources=("llm", "heuristic"),
        training_surface="Goal-vector imitation from traces plus online outcome eval.",
        effectiveness_test="Goal source changes; downstream role/action distribution changes with goal weights.",
    ),
    "diplomat": AgentDesignSpec(
        name="diplomat",
        agent_type="llm_actor",
        purpose="Choose exact legal treaty/player actions grounded in relation state and game theory.",
        freeciv_ctrl_types=("dipl", "player"),
        observation_keys=("others_player", "others_unit", "others_city", "dipl"),
        reads=("brain.goal", "brain.directive", "government.context", "env.explanation", "foreign_relations", "fronts", "strategic_flags", "memory"),
        writes=("role.proposal", "government.delegation", "safety.grounding", "memory.event"),
        local_state=("context_digest", "departments", "delegation", "last_action"),
        handoff_sends=("proposal",),
        handoff_receives=("goal", "advisor_report"),
        swarm_mode="native_llm_swarm",
        tools=("environment_frame", "decision_context", "government_plan", "government_context", "tensor_task_board", "agent_state", "office_persona", "freeciv_manual", "strategy_directive", "world_delta", "doctrine_journal", "plan_ledger", "goal_vector", "foreign_relations", "fronts", "border_pressure", "opponent_beliefs", "subagent_reports", "strategic_flags", "verification_audit", "rollout_plan", "recent_events", "agent_memory"),
        subagents=("intelligence_director", "diplomacy_review", "defense_planner", "public_mood", "verification_auditor"),
        allowed_sources=("llm", "heuristic"),
        training_surface="Legal-action exact-match distillation and diplomacy grounding checks.",
        effectiveness_test="Rejects ungrounded concessions; treaty choices track stance/trust/threat.",
    ),
    "science": AgentDesignSpec(
        name="science",
        agent_type="llm_actor",
        purpose="Choose exact legal tech actions from strategic and advisor context.",
        freeciv_ctrl_types=("tech",),
        observation_keys=("player", "tech"),
        reads=("brain.goal", "brain.directive", "government.context", "env.explanation", "fronts", "subagent_reports", "strategic_flags", "memory"),
        writes=("role.proposal", "government.delegation", "memory.event"),
        local_state=("context_digest", "departments", "delegation", "last_action"),
        handoff_sends=("proposal",),
        handoff_receives=("goal", "advisor_report"),
        swarm_mode="native_llm_swarm",
        tools=("environment_frame", "decision_context", "government_plan", "government_context", "tensor_task_board", "agent_state", "office_persona", "freeciv_manual", "strategy_directive", "world_delta", "plan_ledger", "goal_vector", "fronts", "subagent_reports", "strategic_flags", "rollout_plan", "historical_doctrine", "recent_events", "agent_memory"),
        subagents=("research_planner", "economy_planner", "strategy_tutor", "historian_archivist"),
        allowed_sources=("llm", "heuristic"),
        training_surface="Legal tech choice imitation from traces and minigame rewards.",
        effectiveness_test="Chosen tech is legal and matches current threat/economy/goal pressure.",
    ),
    "military": AgentDesignSpec(
        name="military",
        agent_type="tensor_executor",
        purpose="Execute combat-capable unit actions under goal/front constraints.",
        freeciv_ctrl_types=("unit",),
        observation_keys=("unit", "others_unit", "city", "others_city"),
        reads=("brain.goal", "brain.opening", "brain.directive", "env.explanation", "fronts", "foreign_relations", "env.legal_actions"),
        writes=("role.proposal", "tensor.context"),
        local_state=("context_digest", "departments", "last_action"),
        handoff_sends=("proposal",),
        handoff_receives=("goal", "advisor_report"),
        allowed_sources=("tensor_policy", "heuristic"),
        training_surface="Goal-conditioned policy on battle/defense slices and arena border-war role envs.",
        effectiveness_test="Policy action changes under counterfactual military goal and remains legal.",
    ),
    "engineer": AgentDesignSpec(
        name="engineer",
        agent_type="tensor_executor",
        purpose="Execute settlers, workers, roads, mines, and exploration actions.",
        freeciv_ctrl_types=("unit",),
        observation_keys=("unit", "city"),
        reads=("brain.goal", "brain.opening", "brain.directive", "env.explanation", "city_plans", "settlement_planner", "env.legal_actions"),
        writes=("role.proposal", "tensor.context"),
        local_state=("context_digest", "departments", "last_action"),
        handoff_sends=("proposal",),
        handoff_receives=("goal", "advisor_report"),
        allowed_sources=("tensor_policy", "heuristic"),
        training_surface="Development minitasks, extracted unit slices, and arena settler-race role envs.",
        effectiveness_test="Settler/worker choices track expansion and city-plan pressure.",
    ),
    "governor": AgentDesignSpec(
        name="governor",
        agent_type="tensor_executor",
        purpose="Execute city production choices under build focus and city-plan context.",
        freeciv_ctrl_types=("city",),
        observation_keys=("city",),
        reads=("brain.goal", "brain.opening", "brain.directive", "env.explanation", "city_plans", "fronts", "env.legal_actions"),
        writes=("role.proposal", "tensor.context"),
        local_state=("context_digest", "departments", "last_action"),
        handoff_sends=("proposal",),
        handoff_receives=("goal", "advisor_report"),
        allowed_sources=("tensor_policy", "heuristic"),
        training_surface="Build-city/dev minitasks, extracted city slices, and arena city-growth role envs.",
        effectiveness_test="Production tracks city-plan focus and remains legal.",
    ),
    "economy": AgentDesignSpec(
        name="economy",
        agent_type="tensor_executor",
        purpose="Execute government and tax/science/luxury controls.",
        freeciv_ctrl_types=("gov",),
        observation_keys=("player",),
        reads=("brain.goal", "brain.directive", "env.explanation", "fronts", "economy_planner", "env.legal_actions"),
        writes=("role.proposal", "tensor.context"),
        local_state=("context_digest", "departments", "last_action"),
        handoff_sends=("proposal",),
        handoff_receives=("goal", "advisor_report"),
        allowed_sources=("heuristic", "tensor_policy"),
        training_surface="Trace distillation and arena brain/economy coupling tests.",
        effectiveness_test="Budget choices track tech/military posture.",
    ),
    "utility": AgentDesignSpec(
        name="utility",
        agent_type="heuristic_fallback",
        purpose="Last-resort legal fallback when specialists produce no valid proposal.",
        freeciv_ctrl_types=ENV_CTRL_TYPES,
        reads=("env.legal_actions", "completed_actors_this_turn"),
        writes=("role.proposal", "safety.grounding"),
        local_state=("last_action",),
        handoff_sends=("proposal",),
        handoff_receives=("observation",),
        allowed_sources=("utility", "heuristic"),
        training_surface="No training; monitored by fallback counters.",
        effectiveness_test="Rare usage; always legal; never overrides valid specialists.",
    ),
    "threat_map": AgentDesignSpec(
        "threat_map", "advisor", "Compress foreign pressure into fronts.", (),
        ("others_player", "others_unit", "others_city"), ("foreign_relations",), ("fronts", "advisor.report"),
        ("advisor_report",), ("observation",), local_state=("context_digest", "last_report"), subagents=(), training_surface="Rule audit.",
        effectiveness_test="Front threat correlates with visible enemy pressure.",
    ),
    "settlement_planner": AgentDesignSpec(
        "settlement_planner", "advisor", "Plan expansion pressure without moving settlers.", (),
        ("city", "unit"), ("brain.goal", "env.legal_actions"), ("advisor.report", "memory.event"),
        ("advisor_report",), ("goal",), local_state=("context_digest", "last_report"), training_surface="Rule audit.",
        effectiveness_test="Expansion reports change governor/engineer decisions.",
    ),
    "defense_planner": AgentDesignSpec(
        "defense_planner", "advisor", "Turn front pressure into defensive priorities.", (),
        ("city", "unit", "others_unit"), ("fronts", "foreign_relations"), ("advisor.report", "memory.event"),
        ("advisor_report",), ("goal",), local_state=("context_digest", "last_report"), training_surface="Rule audit.",
        effectiveness_test="Defense posture changes city/unit priorities under threat.",
    ),
    "mechanics_tutor": AgentDesignSpec(
        "mechanics_tutor", "advisor", "Convert Freeciv mechanics knowledge into advisory hints.", (),
        ("city", "unit"), ("env.legal_actions", "brain.goal", "memory"), ("advisor.report", "government.latent_request"),
        ("advisor_report", "latent_request"), ("observation", "goal"), local_state=("context_digest", "last_report"),
        training_surface="Trace/outcome audit; later distill hint usefulness from growth deltas.",
        effectiveness_test="Slow expansion creates latent interior requests without choosing env actions.",
    ),
    "strategy_tutor": AgentDesignSpec(
        "strategy_tutor", "advisor", "Convert long-horizon game doctrine into parent-level questions.", (),
        ("city", "unit", "player"), ("brain.goal", "fronts", "env.legal_actions", "memory"), ("advisor.report", "government.latent_request"),
        ("advisor_report", "latent_request"), ("observation", "goal"), local_state=("context_digest", "last_report"),
        training_surface="Trace/outcome audit; later train from advisor interventions that improve 50+ turn growth.",
        effectiveness_test="Long-horizon bottlenecks create latent requests without choosing env actions.",
    ),
    "cartographer_logistics": AgentDesignSpec(
        "cartographer_logistics", "advisor",
        "Summarize map visibility, frontier logistics, routes, settler availability, and worker affordances.",
        (), ("map", "city", "unit"), ("fronts", "env.legal_actions", "brain.goal"), ("logistics_plan", "advisor.report", "government.latent_request", "memory.event"),
        ("advisor_report", "latent_request"), ("observation", "goal"), local_state=("context_digest", "last_report"),
        training_surface="Live/extracted map slices; validate that logistics reports change engineer/governor tensor task pressure.",
        effectiveness_test="Early expansion logistics produce different city/unit task pressure on identical goals with different map/legal surfaces.",
    ),
    "city_health_monitor": AgentDesignSpec(
        "city_health_monitor", "advisor",
        "Detect city population, food, unrest, disease, and production-option pressure.",
        (), ("city",), ("city", "env.legal_actions", "fronts"), ("city_health_plan", "advisor.report", "government.latent_request", "memory.event"),
        ("advisor_report", "latent_request"), ("observation", "goal"), local_state=("context_digest", "last_report"),
        training_surface="Extracted city health slices and live traces with starvation/unrest/population signals.",
        effectiveness_test="City health counterfactuals change governor task pressure without emitting env actions.",
    ),
    "territory_manager": AgentDesignSpec(
        "territory_manager", "advisor",
        "Split low-level territory management into frontier, worker, route, and scouting work orders.",
        (), ("map", "city", "unit"), ("logistics_plan", "city_health_plan", "env.legal_actions", "fronts"), ("territory_plan", "advisor.report", "government.latent_request", "memory.event"),
        ("advisor_report", "latent_request"), ("observation", "goal"), local_state=("context_digest", "last_report"),
        training_surface="Map/worker/settler action slices and third-city teacher traces.",
        effectiveness_test="Territory work orders change focused engineer task priorities on fixed legal surfaces.",
    ),
    "intelligence_director": AgentDesignSpec(
        "intelligence_director", "advisor",
        "CICERO-style rival-belief head: separates hidden opponent intent from public diplomatic action.",
        (), ("others_player", "others_unit", "others_city", "dipl"), ("foreign_relations", "fronts", "memory"), ("opponent_beliefs", "advisor.report", "government.latent_request", "memory.event"),
        ("advisor_report", "latent_request"), ("observation", "goal", "proposal"), local_state=("context_digest", "last_report"),
        training_surface="Counterfactual diplomacy/defense traces with changed trust, threat, embassy, and visible unit/city evidence.",
        effectiveness_test="Diplomat/defense routing changes when rival belief rows change while legal actions stay fixed.",
    ),
    "verification_auditor": AgentDesignSpec(
        "verification_auditor", "advisor",
        "Audit whether source ownership, fallback rate, and visible outcomes match the plan.",
        (), ("city", "player"), ("metrics", "interaction_trace", "government.plan", "subagent_reports"), ("verification_audit", "advisor.report", "government.latent_request", "memory.event"),
        ("advisor_report", "latent_request"), ("observation", "goal"), local_state=("context_digest", "last_report"),
        training_surface="Trace validation and live benchmark reports; no env policy.",
        effectiveness_test="Regressions in growth or fallback rate create bounded latent requests and block promotion.",
    ),
    "war_games_council": AgentDesignSpec(
        "war_games_council", "advisor",
        "Run cheap abstract agenda forecasts for expansion, defense, science, and diplomacy tradeoffs.",
        (), ("city", "unit", "others_unit"), ("brain.goal", "fronts", "logistics_plan", "env.legal_actions"), ("wargame_forecasts", "advisor.report", "memory.event"),
        ("advisor_report",), ("observation", "goal"), local_state=("context_digest", "last_report"),
        training_surface="Extracted arena/minitask comparisons between forecasted and realized deltas.",
        effectiveness_test="Government agenda shifts under controlled forecast counterfactuals and improves repeated-seed outcomes.",
    ),
    "mcts_rollout_planner": AgentDesignSpec(
        "mcts_rollout_planner", "advisor",
        "Run bounded MCTS-like abstract future-state rollouts over agenda choices.",
        (), ("city", "unit", "others_unit", "tech", "dipl"), ("brain.goal", "fronts", "logistics_plan", "territory_plan", "city_health_plan", "env.legal_actions"), ("rollout_plan", "advisor.report", "government.latent_request", "memory.event"),
        ("advisor_report", "latent_request"), ("observation", "goal"), local_state=("context_digest", "last_report"),
        training_surface="Compare abstract rollout ranking against extracted arena and live repeated-seed outcomes.",
        effectiveness_test="Rollout best action changes tensor task pressure and predicts better agenda choices than no-rollout baseline.",
    ),
    "historian_archivist": AgentDesignSpec(
        "historian_archivist", "advisor",
        "Compress recent events, subagent reports, and memory into durable natural-language doctrine.",
        (), ("player", "city"), ("recent_events", "subagent_reports", "memory"), ("historical_doctrine", "advisor.report", "memory.event"),
        ("advisor_report",), ("observation", "goal"), local_state=("context_digest", "last_report", "memory_refs"),
        training_surface="Memory ablations: compare same LLM with and without doctrine summaries over repeated scenarios.",
        effectiveness_test="Long-horizon LLM goals change after relevant historical doctrine while legality remains stable.",
    ),
    "training_director": AgentDesignSpec(
        "training_director", "advisor",
        "Map runtime traces into focused tensor/delegation training priorities.",
        (), ("player", "city", "unit"), ("metrics", "tensor_agent_counts", "source_counts"), ("training_priorities", "advisor.report", "memory.event"),
        ("advisor_report",), ("observation", "goal"), local_state=("context_digest", "last_report"),
        training_surface="Trace corpus audits and BC/PPO promotion reports.",
        effectiveness_test="Weak executor coverage produces targeted data-collection priorities instead of generic training advice.",
    ),
    "public_mood": AgentDesignSpec(
        "public_mood", "advisor", "Track domestic consent, legitimacy pressure, and unrest risk.", (),
        ("city", "player"), ("brain.goal", "fronts", "government.plan"), ("advisor.report", "government.latent_request"),
        ("advisor_report", "latent_request"), ("observation", "goal"), local_state=("context_digest", "last_report"),
        training_surface="Synthetic and live traces where growth/stability affect later government routing.",
        effectiveness_test="Low consent routes parent attention to interior/defense without emitting env actions.",
    ),
    "ambition_broker": AgentDesignSpec(
        "ambition_broker", "advisor", "Surface faction ambition and promotion pressure in the office-holder ecosystem.", (),
        ("player",), ("ecosystem", "government.plan", "memory"), ("advisor.report", "government.latent_request"),
        ("advisor_report", "latent_request"), ("government_call",), local_state=("context_digest", "last_report"),
        training_surface="No env policy; validated with personality/succession counterfactuals.",
        effectiveness_test="High-ambition holders create bounded latent requests visible to the leader.",
    ),
    "succession_council": AgentDesignSpec(
        "succession_council", "advisor", "Preserve regime continuity as office holders age or lose legitimacy.", (),
        ("player",), ("ecosystem", "government.plan", "memory"), ("advisor.report", "government.latent_request"),
        ("advisor_report", "latent_request"), ("government_call",), local_state=("context_digest", "last_report"),
        training_surface="No env policy; validated by deterministic succession and continuity traces.",
        effectiveness_test="Aged or unstable holders create succession-risk reports and replacement events.",
    ),
    "diplomacy_review": AgentDesignSpec(
        "diplomacy_review", "advisor", "Review treaty proposals and escalate veto/warn requests.", (),
        ("others_player", "dipl"), ("foreign_relations", "fronts", "government.plan"), ("advisor.report", "government.review", "government.latent_request"),
        ("advisor_report", "latent_request"), ("proposal", "goal"), local_state=("context_digest", "last_report"),
        training_surface="Counterfactual diplomacy review traces with hostile/cooperative relations.",
        effectiveness_test="Hostile concessions become review vetoes under appropriate authority policy.",
    ),
    "research_planner": AgentDesignSpec(
        "research_planner", "advisor", "Rank tech intent for strategist/science.", (),
        ("player",), ("brain.goal", "fronts", "env.legal_actions"), ("advisor.report", "memory.event"),
        ("advisor_report",), ("goal",), local_state=("context_digest", "last_report"), training_surface="Rule audit.",
        effectiveness_test="Research queue influences science action.",
    ),
    "economy_planner": AgentDesignSpec(
        "economy_planner", "advisor", "Summarize tax/government posture.", (),
        ("player",), ("brain.goal", "fronts"), ("advisor.report", "memory.event"),
        ("advisor_report",), ("goal",), local_state=("context_digest", "last_report"), training_surface="Rule audit.",
        effectiveness_test="Economy target rates influence economy/governor behavior.",
    ),
    "city_plan": AgentDesignSpec(
        "city_plan", "advisor", "Translate goals/advisor outputs into city-local production plans.", (),
        ("city",), ("brain.goal", "fronts", "settlement_planner", "defense_planner"), ("city_plans", "advisor.report"),
        ("advisor_report",), ("goal", "advisor_report"), local_state=("context_digest", "last_report"), training_surface="Rule audit.",
        effectiveness_test="Governor tensor context includes city_plan and follows focus.",
    ),
    "interaction_budget": AgentDesignSpec(
        "interaction_budget", "advisor", "Route expensive LLM reasoning to high-value decisions.", (),
        ("player", "others_player"), ("brain.goal", "fronts", "foreign_relations"), ("strategic_flags", "advisor.report"),
        ("advisor_report",), ("goal",), local_state=("context_digest", "last_report"), training_surface="Rule audit.",
        effectiveness_test="LLM calls concentrate on diplomacy/science/high-threat turns.",
    ),
    "coordinator": AgentDesignSpec(
        "coordinator", "system_router", "Build one shared RoleContext and gather all role proposals.",
        reads=("env.state", "env.legal_actions", "brain.goal"), writes=("coordination",),
        handoff_sends=("observation",), handoff_receives=("observation", "goal"),
        training_surface="No learning; architectural contract tests.",
        effectiveness_test="All roles see same blackboard turn/state.",
    ),
    "arbiter": AgentDesignSpec(
        "arbiter", "system_selector", "Select one legal proposal using role priority, goals, urgency, and fusion scores.",
        reads=("role.proposal", "brain.goal", "safety.grounding"), writes=("safety.grounding",),
        handoff_sends=("action",), handoff_receives=("proposal",),
        training_surface="Future learned critic or SayCan-style fusion.",
        effectiveness_test="Selected proposal is legal and traceable to one source/role.",
    ),
}


AGENT_DESIGN_SPECS.update({
    "settlement_executor": AgentDesignSpec(
        "settlement_executor", "tensor_executor",
        "Focused engineer subexecutor for settlers and city founding.",
        (), ("unit",), ("tensor_task_board", "government.context", "env.legal_actions"),
        ("tensor.context",), ("goal", "task_board"),
        local_state=("last_action", "memory_refs"),
        training_surface="Settler-race arena roles plus live third-city teacher traces.",
        effectiveness_test="Founding-city timing improves without illegal actions.",
    ),
    "worker_infrastructure_executor": AgentDesignSpec(
        "worker_infrastructure_executor", "tensor_executor",
        "Focused engineer subexecutor for roads and tile improvements.",
        (), ("unit", "city"), ("tensor_task_board", "city_plans", "env.legal_actions"),
        ("tensor.context",), ("goal", "task_board"),
        local_state=("last_action", "memory_refs"),
        training_surface="Development minitasks and worker slice traces.",
        effectiveness_test="Improves/roads increase after expansion without stealing settler duties.",
    ),
    "recon_executor": AgentDesignSpec(
        "recon_executor", "tensor_executor",
        "Focused engineer subexecutor for exploration and map information.",
        (), ("unit", "others_player"), ("tensor_task_board", "fronts", "env.legal_actions"),
        ("tensor.context",), ("goal", "task_board"),
        local_state=("last_action", "memory_refs"),
        training_surface="Exploration slices and anti-backtrack trace replay.",
        effectiveness_test="Exploration increases map contact while avoiding movement loops.",
    ),
    "field_defense_executor": AgentDesignSpec(
        "field_defense_executor", "tensor_executor",
        "Focused military subexecutor for screens, fortification, and tactical safety.",
        (), ("unit", "others_unit"), ("tensor_task_board", "fronts", "env.legal_actions"),
        ("tensor.context",), ("goal", "task_board"),
        local_state=("last_action", "memory_refs"),
        training_surface="Defense slices and border-war arena roles.",
        effectiveness_test="Threat response improves survival without suicidal attacks.",
    ),
    "city_growth_executor": AgentDesignSpec(
        "city_growth_executor", "tensor_executor",
        "Focused governor subexecutor for settlers, workers, and growth production.",
        (), ("city",), ("tensor_task_board", "city_plans", "env.legal_actions"),
        ("tensor.context",), ("goal", "task_board"),
        local_state=("last_action", "memory_refs"),
        training_surface="City-growth arena role and live expansion traces.",
        effectiveness_test="Settler/worker production improves city-count timing.",
    ),
    "city_defense_executor": AgentDesignSpec(
        "city_defense_executor", "tensor_executor",
        "Focused governor subexecutor for defensive production under threat.",
        (), ("city", "others_unit"), ("tensor_task_board", "fronts", "env.legal_actions"),
        ("tensor.context",), ("goal", "task_board"),
        local_state=("last_action", "memory_refs"),
        training_surface="Defense-production trace slices.",
        effectiveness_test="Defense production activates under threat and stays quiet otherwise.",
    ),
    "city_economy_executor": AgentDesignSpec(
        "city_economy_executor", "tensor_executor",
        "Focused governor subexecutor for economy/science compounding buildings.",
        (), ("city", "player"), ("tensor_task_board", "city_plans", "env.legal_actions"),
        ("tensor.context",), ("goal", "task_board"),
        local_state=("last_action", "memory_refs"),
        training_surface="Economy/science city-production traces.",
        effectiveness_test="Economic buildings appear after growth/defense constraints are satisfied.",
    ),
    "city_micro_executor": AgentDesignSpec(
        "city_micro_executor", "tensor_executor",
        "Focused governor subexecutor for city worker-tile micro when explicitly trained.",
        (), ("city", "map"), ("city_plans", "env.legal_actions", "city_action_safety"),
        ("tensor.context",), ("goal", "task_board"),
        local_state=("last_action", "memory_refs"),
        training_surface="City micro traces from size-one growth incubation bottlenecks.",
        effectiveness_test="Slow starts grow into a third settler without exposing untrained tile-micro actions.",
    ),
})
AGENT_DESIGN_SPECS.update(_government_design_specs())


def design_matrix() -> Dict[str, Dict[str, Any]]:
    return {name: spec.to_dict() for name, spec in AGENT_DESIGN_SPECS.items()}


def validate_agent_design() -> Dict[str, Any]:
    acting = [s for s in AGENT_DESIGN_SPECS.values() if s.freeciv_ctrl_types]
    covered = sorted({ctrl for spec in acting for ctrl in spec.freeciv_ctrl_types})
    advisor_violations = [
        spec.name for spec in AGENT_DESIGN_SPECS.values()
        if spec.agent_type == "advisor" and spec.freeciv_ctrl_types
    ]
    swarm_violations = [
        spec.name for spec in AGENT_DESIGN_SPECS.values()
        if spec.swarm_mode != "none" and spec.agent_type not in LLM_AGENT_TYPES
    ]
    missing_sources = [
        spec.name for spec in acting
        if not spec.allowed_sources
    ]
    return {
        "ok": (
            set(covered) == set(ENV_CTRL_TYPES)
            and not advisor_violations
            and not swarm_violations
            and not missing_sources
        ),
        "covered_ctrl_types": covered,
        "missing_ctrl_types": sorted(set(ENV_CTRL_TYPES) - set(covered)),
        "advisor_action_violations": advisor_violations,
        "swarm_violations": swarm_violations,
        "missing_source_contracts": missing_sources,
        "agent_count": len(AGENT_DESIGN_SPECS),
        "llm_agents": sorted(n for n, s in AGENT_DESIGN_SPECS.items() if s.agent_type in LLM_AGENT_TYPES),
        "tensor_agents": sorted(n for n, s in AGENT_DESIGN_SPECS.items() if s.agent_type in TENSOR_AGENT_TYPES),
        "advisor_agents": sorted(n for n, s in AGENT_DESIGN_SPECS.items() if s.agent_type == "advisor"),
    }


def audit_trace_against_design(records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    violations: List[Dict[str, Any]] = []
    role_counts: Dict[str, int] = {}
    source_counts: Dict[str, int] = {}
    ctrl_counts: Dict[str, int] = {}
    for record in records:
        if record.get("type") != "action":
            continue
        role = str(record.get("role") or "unknown")
        source = str(record.get("source") or "unknown")
        action = record.get("action") or {}
        ctrl = str(action.get("ctrl_type") or "")
        role_counts[role] = role_counts.get(role, 0) + 1
        source_counts[source] = source_counts.get(source, 0) + 1
        ctrl_counts[ctrl] = ctrl_counts.get(ctrl, 0) + 1
        spec = AGENT_DESIGN_SPECS.get(role)
        if spec is None:
            violations.append({"role": role, "reason": "missing agent design spec"})
            continue
        if ctrl and ctrl not in spec.freeciv_ctrl_types:
            violations.append({"role": role, "ctrl_type": ctrl, "reason": "role does not own ctrl_type"})
        if source and source not in spec.allowed_sources:
            violations.append({"role": role, "source": source, "reason": "source not allowed for role"})
    return {
        "ok": not violations,
        "violations": violations,
        "roles": role_counts,
        "sources": source_counts,
        "ctrl_types": ctrl_counts,
        "design": validate_agent_design(),
    }


def swarm_effectiveness_snapshot(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    calls = {
        key.removeprefix("swarm.agent."): float(value)
        for key, value in metrics.items()
        if str(key).startswith("swarm.agent.")
    }
    tool_calls = sum(
        float(value) for key, value in metrics.items()
        if str(key).startswith("swarm.tool.")
    )
    llm_roles = set(validate_agent_design()["llm_agents"])
    wrong_roles = sorted(set(calls) - llm_roles)
    return {
        "ok": bool(calls) and not wrong_roles,
        "swarm_agent_calls": calls,
        "tool_calls": tool_calls,
        "unexpected_swarm_roles": wrong_roles,
        "expected_swarm_roles": sorted(llm_roles),
    }
