"""Freeciv manual references packaged as role-scoped agent knowledge cards."""
from __future__ import annotations

from typing import Any, Dict, Iterable

from pydantic import BaseModel, ConfigDict, Field


class FreecivManualReference(BaseModel):
    """One cited Freeciv mechanic and its agent-facing implication."""

    model_config = ConfigDict(extra="forbid")

    key: str
    title: str
    url: str
    mechanic: str
    agent_takeaway: str


class AgentManualCard(BaseModel):
    """Manual-derived briefing for one agent or subagent."""

    model_config = ConfigDict(extra="forbid")

    agent: str
    specialty: str
    ctrl_types: list[str] = Field(default_factory=list)
    references: list[FreecivManualReference] = Field(default_factory=list)
    operating_rules: list[str] = Field(default_factory=list)
    one_layer_subagents: Dict[str, str] = Field(default_factory=dict)


def _ref(key: str, title: str, url: str, mechanic: str,
         takeaway: str) -> FreecivManualReference:
    return FreecivManualReference(
        key=key, title=title, url=url, mechanic=mechanic,
        agent_takeaway=takeaway,
    )


def _spec(specialty: str, ctrl: list[str], refs: list[str]) -> Dict[str, Any]:
    return {"specialty": specialty, "ctrl_types": ctrl, "refs": refs}


_REFS: Dict[str, FreecivManualReference] = {
    "victory_balance": _ref("victory_balance", "Freeciv Multiplayer Manual: balanced victory", "https://freeciv.fandom.com/wiki/Multiplayer_Game_Manual", "Success requires balancing expansion, military, and technology.", "Do not optimize one department in isolation; preserve empire balance and survival."),
    "turn_movement": _ref("turn_movement", "Freeciv Multiplayer Manual: turns and movement points", "https://freeciv.fandom.com/wiki/Multiplayer_Game_Manual", "Units spend movement points during the turn and cannot carry unused movement forward.", "Price tempo and response risk; avoid burning all mobility when threats are nearby."),
    "starting_assets": _ref("starting_assets", "Freeciv Introduction: starting units", "https://freeciv.fandom.com/wiki/Introduction_to_Freeciv", "Default Freeciv starts commonly include settlers, workers, and an explorer; each has a different early-game job.", "Separate settlement, labor, and scouting decisions instead of treating all unit moves alike."),
    "city_core": _ref("city_core", "Freeciv Manual: Cities", "https://freeciv.fandom.com/wiki/Cities", "Settlers create cities on suitable terrain; cities convert worked land into expansion, technology, and war capacity.", "Treat cities as the production base for every long-term plan."),
    "city_land_work": _ref("city_land_work", "Freeciv Manual 2.0: working land", "https://freeciv.fandom.com/wiki/Game_Manual_2.0/Cities", "A city works its own square for free and citizens extract food, production, and trade from nearby terrain.", "Governor and engineer choices should improve the city tiles that compound food, shields, and trade."),
    "production_upkeep": _ref("production_upkeep", "Freeciv Manual: Economy production points", "https://freeciv.fandom.com/wiki/Economy", "City production first supports units, then accumulates toward the selected unit, building, or wonder.", "Choose production that the empire can support and that matches current goal pressure."),
    "settler_cost": _ref("settler_cost", "Freeciv Manual: settler production cost", "https://freeciv.fandom.com/wiki/Economy", "Building settlers requires production and a citizen; producing the last citizen can disband the city.", "Expand aggressively only when city population and production can absorb the cost."),
    "food_production_trade": _ref("food_production_trade", "Freeciv Introduction: city resources", "https://freeciv.fandom.com/wiki/Introduction_to_Freeciv", "Food grows cities, production builds units/buildings, and trade becomes tax, luxury, or science.", "Translate macro goals into explicit food/production/trade pressure for city and tax decisions."),
    "research_unlocks": _ref("research_unlocks", "Freeciv Introduction: Research", "https://freeciv.fandom.com/wiki/Introduction_to_Freeciv", "Research has dependencies and unlocks units, buildings, wonders, and governments.", "Pick legal techs that unlock the next operational bottleneck."),
    "roads_trade_movement": _ref("roads_trade_movement", "Freeciv Introduction: roads", "https://freeciv.fandom.com/wiki/Introduction_to_Freeciv", "Roads can increase trade on some terrain and allow faster movement.", "Engineer road priorities should connect production centers and reduce future movement cost."),
    "combat_model": _ref("combat_model", "Freeciv Introduction: Units and combat", "https://freeciv.fandom.com/wiki/Introduction_to_Freeciv", "Attack, defense, movement, terrain, cities, fortify, damage, and veterancy modify combat outcomes.", "Prefer defended cities, veteran/fortified posture, and local odds over blind attack."),
    "city_conquest": _ref("city_conquest", "Freeciv Manual: city conquest", "https://freeciv.fandom.com/wiki/Cities", "An undefended city can be captured, reducing population and possibly destroying size-one cities.", "Never leave core cities empty when hostile units are near."),
    "diplomacy_contact": _ref("diplomacy_contact", "Freeciv Manual: Diplomacy contact", "https://freeciv.fandom.com/wiki/Diplomacy", "Diplomacy requires meeting another player, usually by adjacency to their unit or city.", "Do not invent treaty options before contact or legal diplomacy affordances exist."),
    "embassy_intel": _ref("embassy_intel", "Freeciv Manual: embassies and intelligence", "https://freeciv.fandom.com/wiki/Diplomacy", "Embassies provide contact and intelligence about government, treasury, trade, and technology.", "Value embassy/contact actions when long-horizon diplomacy or opponent modeling matters."),
    "senate_constraints": _ref("senate_constraints", "Freeciv Manual: Senate and casus belli", "https://freeciv.fandom.com/wiki/Diplomacy", "Representative governments can block war or treaty-breaking unless provoked by casus belli.", "Avoid plans that require illegal or politically blocked escalation."),
    "government_rates": _ref("government_rates", "Freeciv Manual: Government", "https://freeciv.fandom.com/wiki/Game_Manual_2.0/Government", "Government affects rates, free support, trade, happiness, corruption, and war pressure.", "Treat government/rate choices as empire-wide constraints on all departments."),
}


_CARD_SPECS: Dict[str, Dict[str, Any]] = {
    "strategist": _spec("civilization balance and long-horizon doctrine", [],
                        ["victory_balance", "starting_assets", "city_core", "food_production_trade", "research_unlocks", "government_rates"]),
    "diplomat": _spec("contact, treaties, reputation, and opponent intent", ["dipl", "player"],
                      ["diplomacy_contact", "embassy_intel", "senate_constraints", "victory_balance"]),
    "science": _spec("technology selection and unlock planning", ["tech"],
                     ["research_unlocks", "food_production_trade", "victory_balance", "government_rates"]),
    "military": _spec("combat, deterrence, and city defense", ["unit"],
                      ["combat_model", "city_conquest", "turn_movement", "government_rates"]),
    "engineer": _spec("settlers, workers, roads, and expansion tempo", ["unit"],
                      ["starting_assets", "city_core", "settler_cost", "roads_trade_movement", "turn_movement"]),
    "governor": _spec("city production, growth, and local build queues", ["city"],
                      ["city_core", "city_land_work", "production_upkeep", "settler_cost", "food_production_trade", "government_rates"]),
    "economy": _spec("tax/science/luxury posture and solvency", ["gov", "player"],
                     ["food_production_trade", "production_upkeep", "government_rates", "research_unlocks"]),
    "settlement_planner": _spec("where expansion pressure should go next", [],
                                ["starting_assets", "city_core", "settler_cost", "turn_movement"]),
    "cartographer_logistics": _spec("map visibility, routes, frontier logistics, and worker/settler affordances", [],
                                    ["starting_assets", "roads_trade_movement", "turn_movement", "city_core"]),
    "territory_manager": _spec("territory-local work orders for settlers, workers, roads, and scouting", [],
                               ["starting_assets", "roads_trade_movement", "city_land_work", "turn_movement"]),
    "city_health_monitor": _spec("city population, food, unrest, disease, and production-option pressure", [],
                                 ["city_core", "city_land_work", "settler_cost", "food_production_trade", "government_rates"]),
    "city_plan": _spec("city-local production recommendations", [],
                       ["city_core", "city_land_work", "production_upkeep", "settler_cost"]),
    "threat_map": _spec("visible enemy pressure and city risk", [],
                        ["combat_model", "city_conquest", "turn_movement"]),
    "defense_planner": _spec("defensive posture and mobilization priorities", [],
                             ["combat_model", "city_conquest", "government_rates"]),
    "mechanics_tutor": _spec("Freeciv mechanic hints for parent departments", [], ["city_core", "settler_cost", "roads_trade_movement", "research_unlocks", "victory_balance"]),
    "strategy_tutor": _spec("long-horizon doctrine and bottleneck diagnosis", [], ["victory_balance", "city_core", "research_unlocks", "combat_model", "government_rates"]),
    "war_games_council": _spec("abstract agenda forecasts for expansion, defense, science, and diplomacy tradeoffs", [],
                               ["victory_balance", "combat_model", "research_unlocks", "diplomacy_contact"]),
    "mcts_rollout_planner": _spec("bounded abstract future-state forecasts for agenda pressure", [],
                                  ["victory_balance", "city_core", "combat_model", "research_unlocks"]),
    "historian_archivist": _spec("durable doctrine compression from event history and memory", [],
                                 ["victory_balance", "city_core", "government_rates"]),
    "training_director": _spec("trace evidence and focused tensor-agent curriculum priorities", [],
                               ["victory_balance", "starting_assets", "city_core", "combat_model"]),
    "public_mood": _spec("domestic legitimacy pressure from growth, safety, and solvency", [], ["city_core", "city_conquest", "government_rates", "victory_balance"]),
    "ambition_broker": _spec("office ambition and faction pressure bounded by institutional goals", [], ["victory_balance", "government_rates"]),
    "succession_council": _spec("continuity of institutional knowledge across regime turnover", [], ["victory_balance", "government_rates"]),
    "diplomacy_review": _spec("treaty risk review and authority escalation", [], ["diplomacy_contact", "embassy_intel", "senate_constraints", "combat_model"]),
    "intelligence_director": _spec("opponent belief, intent, trust, and negotiation leverage modeling", [],
                                  ["diplomacy_contact", "embassy_intel", "senate_constraints", "combat_model"]),
    "verification_auditor": _spec("outcome and source-governance verification", [],
                                  ["victory_balance", "city_core", "combat_model", "research_unlocks"]),
    "research_planner": _spec("tech agenda compression for science/strategist", [],
                              ["research_unlocks", "food_production_trade", "victory_balance"]),
    "economy_planner": _spec("rate/government budget posture", [],
                             ["production_upkeep", "government_rates"]),
    "interaction_budget": _spec("when LLM reasoning is worth the turn latency", [],
                                ["turn_movement", "victory_balance"]),
    "government_leader": _spec("cabinet routing and one-layer delegation", [],
                               ["victory_balance", "turn_movement", "government_rates"]),
    "utility": _spec("legal fallback only", ["unit", "city", "tech", "gov", "dipl", "player"],
                     ["turn_movement"]),
}

_PARENT_SUBAGENTS: Dict[str, Dict[str, str]] = {
    "strategist": {
        "settlement_planner": "Compress city/settler facts into expansion pressure; never emits env actions.",
        "cartographer_logistics": "Compress map, frontier, movement, and worker affordances into logistics pressure.",
        "territory_manager": "Splits frontier, road, worker, and scouting needs into territory work orders.",
        "city_health_monitor": "Flags population, food, unrest, disease, and city-option pressure for governor context.",
        "mechanics_tutor": "Adds Freeciv mechanic hints when the parent misses early-game bottlenecks.",
        "strategy_tutor": "Frames long-horizon doctrine questions without choosing concrete actions.",
        "public_mood": "Summarizes legitimacy and domestic consent pressure.",
        "ambition_broker": "Surfaces faction ambition so divergence is visible and bounded.",
        "succession_council": "Keeps regime turnover and institutional continuity visible.",
        "intelligence_director": "Models rival beliefs, uncertainty, trust, and likely diplomatic posture.",
        "verification_auditor": "Checks whether source mix and visible outcomes match the strategic plan.",
        "mcts_rollout_planner": "Runs bounded abstract future-state forecasts to rank agenda pressure; not yet true MCTS.",
        "war_games_council": "Forecasts agenda tradeoffs without touching live env state.",
        "historian_archivist": "Compresses recent events into durable doctrine for small LLM context.",
        "training_director": "Maps weak executor coverage into training-data priorities.",
        "defense_planner": "Compress front/city risk into defense pressure; informs military/governor urgency.",
        "research_planner": "Ranks tech intent by unlock value and current pressure.",
        "economy_planner": "Summarizes treasury/rate posture and solvency constraints.",
    },
    "diplomat": {
        "intelligence_director": "Models rival intent before any treaty or player action is proposed.",
        "defense_planner": "Explains whether treaty behavior should deter, de-escalate, or buy time.",
        "diplomacy_review": "Reviews concessions/aggression against relation facts and authority policy.",
        "public_mood": "Explains whether domestic consent can support risky diplomacy.",
        "verification_auditor": "Checks that diplomacy is grounded and not hiding fallback behavior.",
    },
    "science": {
        "research_planner": "Narrows legal technologies to unlocks relevant to the goal vector.",
        "economy_planner": "Explains whether the economy can afford science-heavy posture.",
        "strategy_tutor": "Links research choices to long-horizon doctrine.",
        "historian_archivist": "Preserves prior tech and doctrine lessons across regime changes.",
    },
    "government_leader": {
        "settlement_planner": "Interior expansion scout.",
        "cartographer_logistics": "Interior map and route logistics scout.",
        "territory_manager": "Interior territory work-order planner.",
        "city_health_monitor": "Interior city health and population-pressure monitor.",
        "mechanics_tutor": "Freeciv mechanic tutor.",
        "strategy_tutor": "Long-horizon doctrine tutor.",
        "public_mood": "Domestic legitimacy monitor.",
        "ambition_broker": "Faction and career-political pressure monitor.",
        "succession_council": "Regime continuity monitor.",
        "city_plan": "Interior production planner.",
        "threat_map": "Defense and foreign-affairs pressure sensor.",
        "intelligence_director": "Foreign-affairs rival belief and intent model.",
        "defense_planner": "Defense mobilization advisor.",
        "research_planner": "Science agenda advisor.",
        "economy_planner": "Treasury posture advisor.",
        "interaction_budget": "Operations budget advisor.",
        "verification_auditor": "Operations verification advisor.",
        "mcts_rollout_planner": "Operations bounded abstract forecast advisor.",
        "war_games_council": "Operations abstract forecast advisor.",
        "historian_archivist": "Operations memory/doctrine compressor.",
        "training_director": "Operations training-priority advisor.",
    },
}

def manual_card_for_agent(agent: str) -> AgentManualCard:
    """Return a complete manual card for an agent name or department alias."""
    name = _canonical_agent(agent)
    spec = _CARD_SPECS.get(name, _CARD_SPECS["strategist"])
    return AgentManualCard(
        agent=str(agent),
        specialty=str(spec["specialty"]),
        ctrl_types=list(spec["ctrl_types"]),
        references=[_REFS[key] for key in spec["refs"]],
        operating_rules=[ref.agent_takeaway for ref in (_REFS[key] for key in spec["refs"])],
        one_layer_subagents=dict(_PARENT_SUBAGENTS.get(name, {})),
    )


def compact_manual_card(agent: str, *, max_refs: int = 4) -> Dict[str, Any]:
    """Return a prompt/context-sized manual briefing for one agent."""
    card = manual_card_for_agent(agent)
    return {
        "agent": card.agent,
        "specialty": card.specialty,
        "ctrl_types": card.ctrl_types,
        "operating_rules": card.operating_rules[:max_refs],
        "references": [
            {
                "title": ref.title,
                "url": ref.url,
                "mechanic": ref.mechanic,
                "takeaway": ref.agent_takeaway,
            }
            for ref in card.references[:max_refs]
        ],
        "one_layer_subagents": card.one_layer_subagents,
    }


def parent_manual_context(parent: str,
                          subagents: Iterable[str] = ()) -> Dict[str, Any]:
    """Return parent card plus direct child cards for one-layer orchestration."""
    children = list(subagents)
    return {
        "parent": compact_manual_card(parent),
        "subagents": {
            child: compact_manual_card(child, max_refs=3)
            for child in children
        },
    }


def _canonical_agent(agent: str) -> str:
    name = str(agent)
    if name.endswith("_department"):
        return "government_leader"
    return name
