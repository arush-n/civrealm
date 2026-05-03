"""Small generated traces for architecture tests.

These keep tests independent from large, disposable files in ``traces/`` while
still exercising the same legality/source/handoff validators.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


GOAL = {
    "expansion": 0.55,
    "military": 0.12,
    "tech": 0.20,
    "diplomacy": 0.13,
    "primary_rival": None,
    "tech_focus": ["Pottery", "Currency"],
    "build_focus": ["Settlers", "Workers", "Granary"],
    "stance": {},
    "notes": (
        "executive_order:Expand through settlement while the identity stays "
        "evidence-grounded. roles=engineer,governor doctrine=expansion; "
        "council:expansion/frontier_push ->expansion"
    ),
}


def write_fixture_trace(path: str | Path, *, mode: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(_records_for_mode(mode))
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _records_for_mode(mode: str) -> Iterable[Dict[str, Any]]:
    if mode == "heuristic":
        source_for_role = {
            "engineer": "heuristic",
            "governor": "heuristic",
            "science": "heuristic",
            "economy": "heuristic",
        }
        goal_source = "heuristic"
    else:
        source_for_role = {
            "engineer": "tensor_policy",
            "governor": "tensor_policy",
            "science": "llm",
            "economy": "tensor_policy",
        }
        goal_source = "llm"

    actions = [
        ("engineer", "unit", 101, "build city", ["build city", "move North"], "settlement_planner"),
        ("engineer", "unit", 102, "build road", ["build road", "move East"], "settlement_planner"),
        ("engineer", "unit", 103, "move North", ["move North", "sentry"], "threat_map"),
        ("governor", "city", 201, "produce Settlers", ["produce Settlers", "produce Granary"], "city_plan"),
        ("science", "tech", "cur_player", "research tech Pottery 63", ["research tech Pottery 63"], "research_planner"),
        ("economy", "gov", "cur_player", "set tax 50 science 50 luxury 0", ["set tax 50 science 50 luxury 0"], "economy_planner"),
    ]
    for idx, (role, ctrl, actor, action_name, legal, advisor) in enumerate(actions):
        source = source_for_role[role]
        yield _action_record(
            idx,
            role=role,
            source=source,
            ctrl=ctrl,
            actor=actor,
            action_name=action_name,
            legal=legal,
            advisor=advisor,
        )
    yield {
        "type": "summary",
        "snapshot": {
            "metrics": {
                f"goal_source.{goal_source}": 6.0,
                "fallback.invalid_llm": 0.0,
                "fallback.invalid_tensor": 0.0,
            },
        },
    }


def _action_record(idx: int,
                   *,
                   role: str,
                   source: str,
                   ctrl: str,
                   actor: Any,
                   action_name: str,
                   legal: List[str],
                   advisor: str) -> Dict[str, Any]:
    action = {
        "ctrl_type": ctrl,
        "actor_id": actor,
        "action_name": action_name,
    }
    return {
        "type": "action",
        "step_index": idx,
        "turn": 1 + idx // 3,
        "role": role,
        "source": source,
        "score": 0.8,
        "urgency": 0.1,
        "proposal_count": 3,
        "reason": f"{role} fixture action",
        "goal": dict(GOAL),
        "fronts": {"max_threat": 0.0, "mean_trust": 0.5},
        "strategic_flags": {"need_defense": False, "need_diplomacy": False},
        "opening_plan": {"selected_opening": {"name": "rapid_expansion"}},
        "strategy_directive": {
            "selected_directive": {"name": "expand_and_connect"},
            "council_decision": {
                "source": "council",
                "agenda_domain": "expansion",
                "proposal_id": "frontier_push",
                "doctrine": "expansion",
                "executor_handoffs": [
                    {
                        "recipient": "engineer",
                        "kind": "macro_directive",
                        "agenda_domain": "expansion",
                        "proposal_id": "frontier_push",
                        "doctrine": "expansion",
                        "order_text": "engineer expands through legal settlement actions",
                    }
                ],
            },
        },
        "environment_frame": {
            "turn": 1,
            "phase": "founding",
            "facts": {"cities": 1, "units": 4},
            "pressures": {"expansion": 0.8, "defense": 0.1},
            "affordances": {"can_found_city": True, "can_choose_tech": True},
            "tensor_directives": {
                "engineer": ["found_city_if_legal", "connect_cities", "scout"],
                "governor": ["prefer_settlers", "prefer_workers"],
            },
        },
        "government_plan": {
            "turn": 1,
            "agenda": "interior",
            "doctrine": "expansion",
        },
        "government_context": {
            "recipient": role,
            "purpose": "interior expands through scoped executor roles",
            "pressures": {"expansion": 0.8},
            "legal_action_summary": {"ctrl_types": [ctrl]},
        },
        "agent_state": {"name": role, "context_digest": "fixture"},
        "city_plans": {"201": {"focus": "growth", "keywords": ["settlers"]}},
        "subagent_reports": {
            advisor: {
                "purpose": f"{advisor} fixture report",
                "report": {"priority": "expand"},
            },
        },
        "ownership": {"ok": True, "role": role, "ctrl_type": ctrl},
        "fusion": {"total": 0.75},
        "action": action,
        "action_tuple": [ctrl, actor, action_name],
        "legal_actions": legal,
    }
