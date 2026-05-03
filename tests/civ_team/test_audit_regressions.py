from typing import get_type_hints

from civrealm.civ_team.architecture.council_router import _risk_from_goal
from civrealm.civ_team.blackboard import GoalVector


def test_council_router_goal_type_hint_resolves_at_runtime():
    hints = get_type_hints(_risk_from_goal)

    assert hints["goal"] is GoalVector
