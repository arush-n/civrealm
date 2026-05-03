import json

from civrealm.civ_team import CivTeam
from civrealm.civ_team.envs.extracted_freeciv import (
    ExtractedFreecivSliceEnv,
    extract_slices_from_trace_records,
    load_slices,
    save_slices,
)
from civrealm.civ_team.runtime.observability.smoke_validator import validate_trace_records


def _record(role, source, ctrl_type, actor_id, action_name, legal, turn=1):
    return {
        "type": "action",
        "turn": turn,
        "role": role,
        "source": source,
        "goal": {
            "expansion": 0.55,
            "military": 0.15,
            "tech": 0.2,
            "diplomacy": 0.1,
            "tech_focus": ["Trade"],
            "build_focus": ["Settlers", "Granary"],
        },
        "foreign_relations": {
            "3": {
                "player_id": 3,
                "diplomatic_state": "War",
                "threat": 0.5,
                "trust": 0.2,
                "stance": "hostile",
                "strategy": "deter_and_deescalate",
            }
        },
        "fronts": {"max_threat": 0.5, "mean_trust": 0.2},
        "city_plans": {
            str(actor_id): {"focus": "growth", "keywords": ["settlers"], "size": 1}
        } if ctrl_type == "city" else {},
        "strategic_flags": {"need_defense": True, "need_diplomacy": True},
        "subagent_reports": {"city_plan": {"report": {"city_count": 1}}},
        "action": {
            "ctrl_type": ctrl_type,
            "actor_id": actor_id,
            "action_name": action_name,
        },
        "action_tuple": [ctrl_type, actor_id, action_name],
        "legal_actions": legal,
    }


def _records():
    return [
        _record("engineer", "heuristic", "unit", 100, "build city",
                ["build city", "move North"], 1),
        _record("governor", "tensor_policy", "city", 121, "produce Settlers",
                ["produce Settlers", "produce Warriors"], 1),
        _record("science", "llm", "tech", "cur_player", "set tech goal Trade 84",
                ["set tech goal Trade 84", "research tech Pottery 63"], 1),
        _record("diplomat", "llm", "dipl", 3, "add clause Ceasefire 1 0 3",
                ["add clause Ceasefire 1 0 3", "add clause ShareMap 1 0 3"], 2),
    ]


def test_extract_slices_from_trace_records_preserves_freeciv_action_surface():
    slices = extract_slices_from_trace_records(_records(), max_slices=3)

    assert len(slices) == 3
    assert slices[0].ctrl_type == "unit"
    assert slices[0].expected_action == "build city"
    assert slices[1].category == "city_growth"


def test_extracted_env_accepts_only_legal_freeciv_tuples():
    slices = extract_slices_from_trace_records(_records(), max_slices=1)
    env = ExtractedFreecivSliceEnv(slices)

    obs, info = env.reset()
    assert info["available_actions"]["unit"][100]["build city"] is True
    assert obs["unit"][100]["type_rule_name"] == "Settlers"

    _obs, reward, terminated, _truncated, _info = env.step(
        ("unit", 100, "build city")
    )

    assert reward == 1.0
    assert terminated is True


def test_extracted_env_roundtrips_to_json(tmp_path):
    slices = extract_slices_from_trace_records(_records(), max_slices=2)
    path = tmp_path / "slices.json"

    save_slices(path, slices)
    loaded = load_slices(path)

    assert loaded == slices


def test_civteam_runs_extracted_freeciv_slices_without_docker():
    slices = extract_slices_from_trace_records(_records())
    env = ExtractedFreecivSliceEnv(slices, strict=True)
    team = CivTeam(civ_id=0)
    obs, info = env.reset()

    for _ in range(12):
        action = team.act(obs, info)
        obs, _reward, terminated, _truncated, info = env.step(action)
        if terminated:
            break

    assert terminated is True
    assert env.illegal_actions == []
    assert len(env.actions_seen) == len(slices)
    summary = {
        "type": "summary",
        "snapshot": team.snapshot(),
        "game_results": {"extracted": True},
    }
    result = validate_trace_records(
        list(team.blackboard.interaction_trace) + [summary],
        require_nonempty=True,
    )
    assert result["ok"] is True


def test_extracted_env_can_focus_on_specific_categories():
    slices = extract_slices_from_trace_records(
        _records(),
        categories=["diplomacy"],
    )

    assert len(slices) == 1
    assert slices[0].ctrl_type == "dipl"
    assert slices[0].expected_action.startswith("add clause Ceasefire")


def test_extracted_env_can_balance_slices_per_category():
    slices = extract_slices_from_trace_records(
        _records(),
        per_category=1,
    )
    categories = [item.category for item in slices]

    assert categories.count("city_growth") == 1
    assert categories.count("research") == 1
