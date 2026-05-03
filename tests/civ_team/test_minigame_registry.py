import json
import re
from pathlib import Path

from civrealm.civ_team.envs.custom_minigames import MINIGAME_REGISTRY
from civrealm.civ_team.envs.role_curriculum import (
    ROLE_CUSTOM_MINIGAMES,
    ROLE_MINITASKS,
    default_curriculum,
)


POC_IDS = {
    "settle_3_cities_30t_v1",
    "survive_two_civ_attack_40t_v1",
    "currency_by_turn_40_v1",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _builtin_minitask_values():
    text = (_repo_root() / "src/civrealm/envs/freeciv_minitask_env.py").read_text(
        encoding="utf-8"
    )
    return set(re.findall(r'MT_[A-Z0-9_]+\s*=\s*"([^"]+)"', text))


def _poc_json_ids():
    spec_path = _repo_root() / "proof_of_concepts/civ_team_minigames/minigame_specs.json"
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    return {row["id"] for row in data["minigames"]}


def test_poc_minigames_are_registered_and_documented():
    assert POC_IDS.issubset(MINIGAME_REGISTRY)
    assert POC_IDS == _poc_json_ids()


def test_poc_minigames_point_to_existing_builtin_sources():
    builtin = _builtin_minitask_values()

    for minigame_id in POC_IDS:
        spec = MINIGAME_REGISTRY[minigame_id]
        assert spec.tags["source_minitask"] in builtin
        assert callable(spec.env_factory)
        assert callable(spec.reward_fn)
        assert callable(spec.done_fn)
        assert spec.max_steps > 0


def test_poc_reward_and_done_functions_are_defensive_on_plain_dicts():
    settle = MINIGAME_REGISTRY["settle_3_cities_30t_v1"]
    settle_info = {"turn": 12}
    settle_obs = {"city": {1: {}, 2: {}, 3: {}}}
    assert settle.reward_fn(settle_obs, 0.0, settle_info) > 0.0
    assert settle.done_fn(settle_obs, settle_info, 3) is True

    survive = MINIGAME_REGISTRY["survive_two_civ_attack_40t_v1"]
    survive_info = {"turn": 40}
    survive_obs = {"city": {1: {}}, "unit": {10: {}, 11: {}}, "others_unit": {20: {}}}
    assert survive.reward_fn(survive_obs, 0.0, survive_info) > 0.0
    assert survive.done_fn(survive_obs, survive_info, 40) is True

    tech = MINIGAME_REGISTRY["currency_by_turn_40_v1"]
    tech_info = {"turn": 20, "research": {"now_name": "Currency"}}
    assert tech.reward_fn({}, 0.0, tech_info) >= 1.0
    assert tech.done_fn({}, tech_info, 20) is True


def test_role_curriculum_wires_custom_minigames_to_stages():
    for role, custom_ids in ROLE_CUSTOM_MINIGAMES.items():
        assert set(custom_ids).issubset(MINIGAME_REGISTRY)
        curriculum = default_curriculum(role)
        staged_custom = {cid for stage in curriculum.stages for cid in stage.custom}
        assert set(custom_ids).issubset(staged_custom)


def test_role_curriculum_matches_env_action_surfaces():
    assert "development_build_city" in ROLE_MINITASKS["engineer"]
    assert "development_build_city" not in ROLE_MINITASKS["governor"]
    assert "development_citytile_wonder" in ROLE_MINITASKS["governor"]
    assert ROLE_CUSTOM_MINIGAMES["governor"] == []


def test_role_custom_minigames_match_declared_training_role():
    for role, custom_ids in ROLE_CUSTOM_MINIGAMES.items():
        if role == "team":
            continue
        for custom_id in custom_ids:
            spec_role = MINIGAME_REGISTRY[custom_id].tags.get("role")
            assert spec_role == role
