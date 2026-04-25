"""Per-minigame LLM advisors.

Each advisor:
  - Reads `RoleContext` (obs + info + blackboard).
  - Calls Ollama with a minigame-specific JSON-schema prompt.
  - Writes a structured dict onto `blackboard.channels[minigame_id]`.
  - Optionally biases `blackboard.goals` (the GoalVector seen by every role).

The tensor policy head for this minigame reads the same channel back.
This is the LLM->tensor wire for every minigame (in addition to GoalVector).

Advisors run on the strategist's cadence (every N turns, async). They are
NOT in the per-step hot path. Tensor policies operate every step using the
last-good channel value.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from civrealm.civ_team.blackboard import GoalVector, TeamBlackboard
from civrealm.civ_team.llm.cache import LRUCache, state_signature
from civrealm.civ_team.llm.ollama_client import OllamaClient, OllamaConfig


def _llm(info: Dict[str, Any]) -> Dict[str, Any]:
    return (info or {}).get("llm_info") or {}


# --- Base ------------------------------------------------------------------

class MinigameAdvisor:
    """Base. Subclasses must define id + system prompt + update()."""
    id: str = "base"
    system_prompt: str = ""

    def __init__(self,
                 client: Optional[OllamaClient] = None,
                 config: Optional[OllamaConfig] = None,
                 cache_size: int = 64):
        self.client = client or OllamaClient(config)
        self.cache = LRUCache(capacity=cache_size)

    # Subclasses override.
    def build_user_prompt(self, ctx) -> str:
        raise NotImplementedError

    def parse(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return data or {}

    def goal_bias(self, channel: Dict[str, Any]) -> Optional[GoalVector]:
        """Optional: derive a GoalVector from the parsed channel."""
        return None

    # Driver --------------------------------------------------------------
    def update(self, ctx) -> Dict[str, Any]:
        bb: TeamBlackboard = ctx.blackboard
        sig = state_signature(ctx.info, extra={"minigame": self.id})
        hit = self.cache.get(sig)
        if hit is not None:
            channel = hit
        else:
            try:
                data = self.client.chat_json([
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": self.build_user_prompt(ctx)},
                ])
                channel = self.parse(data or {})
                self.cache.put(sig, channel)
            except Exception as exc:
                bb.log_event(f"advisor {self.id} failed: {exc!r}")
                channel = bb.channels.get(self.id, {})
        bb.channels[self.id] = channel
        biased = self.goal_bias(channel)
        if biased is not None:
            bb.goals = biased.normalized()
            bb.last_strategist_turn = int(ctx.info.get("turn", bb.turn))
        return channel


# --- Per-minigame advisors -------------------------------------------------

class CoalitionDefenseAdvisor(MinigameAdvisor):
    """Picks priority enemy units to focus fire + suggests fortify cities.

    Channel schema:
      {"target_priority": [unit_id, ...],
       "fortify_cities": [city_id, ...],
       "stance": "hold" | "counter_attack"}
    """
    id = "coalition_defense_v1"
    system_prompt = (
        "You are a Defense Coordinator in Freeciv. Your civ is under multi-civ "
        "attack. Given enemy unit positions and our cities, return JSON: "
        '{"target_priority": [enemy_unit_ids ranked by threat], '
        '"fortify_cities": [city_ids], "stance": "hold"|"counter_attack"}. '
        "Rank enemy targets by (proximity_to_capital, attack_strength)."
    )

    def build_user_prompt(self, ctx) -> str:
        info = ctx.info
        cities = list((_llm(info).get("city", {}) or {}).get("city_dict", {}).keys())
        enemies = list((_llm(info).get("others_unit") or {}).keys())
        return (
            f"Turn={info.get('turn', 0)}\n"
            f"Our cities: {cities}\n"
            f"Enemy units (id list): {enemies}\n"
            "Return the JSON described in the system prompt."
        )

    def parse(self, data):
        return {
            "target_priority": [int(x) for x in (data.get("target_priority") or [])
                                if str(x).lstrip("-").isdigit()],
            "fortify_cities": [int(x) for x in (data.get("fortify_cities") or [])
                                if str(x).lstrip("-").isdigit()],
            "stance": str(data.get("stance", "hold")),
        }

    def goal_bias(self, channel):
        g = GoalVector()
        g.expansion_weight, g.military_weight = 0.05, 0.75
        g.tech_weight, g.diplomacy_weight = 0.10, 0.10
        g.notes = f"coalition_defense: {channel.get('stance', 'hold')}"
        return g


class EconomyBoomAdvisor(MinigameAdvisor):
    """Picks per-city production to maximize population growth.

    Channel: {"build_per_city": {city_id: "Granary"|"Settlers"|...},
              "tech_focus": [tech, ...]}
    """
    id = "economy_boom_v1"
    system_prompt = (
        "You are a City Planner in Freeciv optimizing population growth over 30 "
        "turns. Return JSON: "
        '{"build_per_city": {"<city_id>": "<build_name>"}, '
        '"tech_focus": ["<tech>", ...]}. '
        "Prefer Granary, Aqueduct, Marketplace, Temple."
    )

    def build_user_prompt(self, ctx) -> str:
        info = ctx.info
        city_dict = (_llm(info).get("city", {}) or {}).get("city_dict", {})
        return (
            f"Turn={info.get('turn', 0)}\n"
            f"Our cities (id->size): "
            f"{ {cid: c.get('size', 0) for cid, c in city_dict.items()} }\n"
            "Return the JSON described."
        )

    def parse(self, data):
        bpc = data.get("build_per_city") or {}
        out = {}
        for k, v in bpc.items():
            try:
                out[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
        return {
            "build_per_city": out,
            "tech_focus": [str(t) for t in (data.get("tech_focus") or [])][:6],
        }

    def goal_bias(self, channel):
        g = GoalVector()
        g.expansion_weight, g.military_weight = 0.50, 0.10
        g.tech_weight, g.diplomacy_weight = 0.30, 0.10
        g.tech_focus = channel.get("tech_focus") or [
            "Pottery", "Bronze Working", "Currency"]
        g.build_focus = ["Granary", "Marketplace", "Aqueduct", "Temple"]
        g.notes = "economy_boom: maximize growth"
        return g


class DiplomacyTradeAdvisor(MinigameAdvisor):
    """Picks treaty terms + which rival to trade with.

    Channel: {"target_player_id": int, "offer_terms": ["peace", "trade_tech"],
              "ask_terms": ["tech:Pottery"]}
    """
    id = "diplomacy_trade_v1"
    system_prompt = (
        "You are a Diplomat in Freeciv. Goal: complete a tech trade. "
        "Return JSON: "
        '{"target_player_id": <int>, "offer_terms": [<str>, ...], '
        '"ask_terms": [<str>, ...]}. '
        "Prefer least-hostile rival; offer peace and a low-value tech."
    )

    def build_user_prompt(self, ctx) -> str:
        info = ctx.info
        rivals = list((_llm(info).get("others_player") or {}).keys())
        my_techs = (_llm(info).get("tech", {}) or {}).get("known", [])
        return (
            f"Turn={info.get('turn', 0)}\n"
            f"Rival player ids: {rivals}\n"
            f"My known techs (sample): {list(my_techs)[:8] if my_techs else []}\n"
            "Return the JSON described."
        )

    def parse(self, data):
        try:
            target = int(data.get("target_player_id"))
        except (TypeError, ValueError):
            target = -1
        return {
            "target_player_id": target,
            "offer_terms": [str(t) for t in (data.get("offer_terms") or [])][:4],
            "ask_terms":   [str(t) for t in (data.get("ask_terms") or [])][:4],
        }

    def goal_bias(self, channel):
        g = GoalVector()
        g.expansion_weight, g.military_weight = 0.10, 0.10
        g.tech_weight, g.diplomacy_weight = 0.20, 0.60
        rid = channel.get("target_player_id")
        if isinstance(rid, int) and rid >= 0:
            g.primary_rival_player_id = rid
            g.stance = {rid: "trade"}
        g.notes = "diplomacy_trade: complete one tech trade"
        return g


class NavalExpansionAdvisor(MinigameAdvisor):
    """Picks landing region + transport build city.

    Channel: {"transport_build_city": int,
              "landing_region": [x, y],
              "settler_unit_id": int}
    """
    id = "naval_expansion_v1"
    system_prompt = (
        "You are an Expedition Planner in Freeciv. Goal: settle a city across "
        "water. Return JSON: "
        '{"transport_build_city": <city_id>, "landing_region": [x, y], '
        '"settler_unit_id": <unit_id>}. '
        "Pick the coastal city closest to unexplored landmass."
    )

    def build_user_prompt(self, ctx) -> str:
        info = ctx.info
        cities = (_llm(info).get("city", {}) or {}).get("city_dict", {})
        units = (_llm(info).get("unit", {}) or {}).get("unit_dict", {})
        return (
            f"Turn={info.get('turn', 0)}\n"
            f"Cities (id->coords): "
            f"{ {cid: (c.get('x'), c.get('y')) for cid, c in cities.items()} }\n"
            f"Units (id->name): "
            f"{ {uid: u.get('name') if isinstance(u, dict) else u for uid, u in units.items()} }\n"
            "Return the JSON described."
        )

    def parse(self, data):
        def _i(x, default=-1):
            try:
                return int(x)
            except (TypeError, ValueError):
                return default
        region = data.get("landing_region") or [0, 0]
        if not isinstance(region, list) or len(region) < 2:
            region = [0, 0]
        return {
            "transport_build_city": _i(data.get("transport_build_city")),
            "landing_region": [int(_i(region[0], 0)), int(_i(region[1], 0))],
            "settler_unit_id": _i(data.get("settler_unit_id")),
        }

    def goal_bias(self, channel):
        g = GoalVector()
        g.expansion_weight, g.military_weight = 0.55, 0.15
        g.tech_weight, g.diplomacy_weight = 0.20, 0.10
        g.build_focus = ["Trireme", "Caravel", "Settlers"]
        g.tech_focus = ["Map Making", "Seafaring", "Navigation"]
        g.notes = "naval_expansion: cross water and settle"
        return g


class TechRaceAdvisor(MinigameAdvisor):
    """Picks the next research target on the path to Currency.

    Channel: {"next_tech": str, "build_focus": [str, ...]}
    """
    id = "tech_race_v1"
    system_prompt = (
        "You are a Science Advisor in Freeciv racing to Currency. "
        "Return JSON: "
        '{"next_tech": "<tech name>", "build_focus": ["<building>", ...]}.'
    )

    def build_user_prompt(self, ctx) -> str:
        info = ctx.info
        techs = (_llm(info).get("tech", {}) or {})
        return (
            f"Turn={info.get('turn', 0)}\n"
            f"Known techs: {list(techs.get('known', []))[:8]}\n"
            f"Researchable: {list(techs.get('researchable', []))[:8]}\n"
            "Path: Pottery -> Bronze Working -> Currency. "
            "Return the JSON described."
        )

    def parse(self, data):
        return {
            "next_tech": str(data.get("next_tech", "")),
            "build_focus": [str(b) for b in (data.get("build_focus") or [])][:4],
        }

    def goal_bias(self, channel):
        g = GoalVector()
        g.expansion_weight, g.military_weight = 0.15, 0.10
        g.tech_weight, g.diplomacy_weight = 0.65, 0.10
        nt = channel.get("next_tech")
        g.tech_focus = [nt] if nt else ["Pottery", "Bronze Working", "Currency"]
        g.build_focus = channel.get("build_focus") or ["Library", "Marketplace"]
        g.notes = f"tech_race: research {nt or 'Currency-path'}"
        return g


class FullTeamAdvisor(MinigameAdvisor):
    """Generic strategist that emits a balanced GoalVector for the 50-turn run."""
    id = "full_team_50t_v1"
    system_prompt = (
        "You are the Grand Strategist of a civilization in Freeciv. Score is "
        "computed from cities, units, score deltas. Return JSON: "
        '{"weights": {"expansion": <0..1>, "military": <0..1>, '
        '"tech": <0..1>, "diplomacy": <0..1>}, '
        '"tech_focus": [<tech>, ...], "build_focus": [<bld>, ...]}.'
    )

    def build_user_prompt(self, ctx) -> str:
        info = ctx.info
        return (
            f"Turn={info.get('turn', 0)}, "
            f"cities={len((_llm(info).get('city', {}) or {}).get('city_dict', {}))}, "
            f"units={len((_llm(info).get('unit', {}) or {}).get('unit_dict', {}))}\n"
            "Return the JSON described."
        )

    def parse(self, data):
        w = data.get("weights") or {}
        return {
            "weights": {k: float(w.get(k, 0.25))
                         for k in ("expansion", "military", "tech", "diplomacy")},
            "tech_focus": [str(t) for t in (data.get("tech_focus") or [])][:6],
            "build_focus": [str(b) for b in (data.get("build_focus") or [])][:6],
        }

    def goal_bias(self, channel):
        w = channel["weights"]
        g = GoalVector(
            expansion_weight=w["expansion"], military_weight=w["military"],
            tech_weight=w["tech"], diplomacy_weight=w["diplomacy"],
            tech_focus=channel["tech_focus"], build_focus=channel["build_focus"],
            notes="full_team_50t",
        )
        return g


ADVISOR_REGISTRY = {
    cls.id: cls for cls in [
        CoalitionDefenseAdvisor, EconomyBoomAdvisor, DiplomacyTradeAdvisor,
        NavalExpansionAdvisor, TechRaceAdvisor, FullTeamAdvisor,
    ]
}
