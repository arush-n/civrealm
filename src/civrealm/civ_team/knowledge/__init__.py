"""Knowledge cards that ground CivTeam agents in Freeciv mechanics."""

from civrealm.civ_team.knowledge.freeciv_manual import (
    AgentManualCard,
    FreecivManualReference,
    compact_manual_card,
    manual_card_for_agent,
    parent_manual_context,
)

__all__ = [
    "AgentManualCard",
    "FreecivManualReference",
    "compact_manual_card",
    "manual_card_for_agent",
    "parent_manual_context",
]
