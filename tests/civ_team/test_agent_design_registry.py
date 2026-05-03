import json

from civrealm.civ_team.architecture.agent_design import (
    AGENT_DESIGN_SPECS,
    ENV_CTRL_TYPES,
    audit_trace_against_design,
    design_matrix,
    swarm_effectiveness_snapshot,
    validate_agent_design,
)
from civrealm.civ_team.llm.swarm_runtime import SWARM_AGENT_SPECS
from civrealm.civ_team.architecture.ownership import ROLE_CONTRACTS
from tests.civ_team.trace_fixtures import write_fixture_trace


def test_agent_design_registry_covers_freeciv_surfaces_and_agent_types():
    result = validate_agent_design()

    assert result["ok"] is True
    assert result["covered_ctrl_types"] == sorted(ENV_CTRL_TYPES)
    assert result["llm_agents"] == ["diplomat", "science", "strategist"]
    assert result["tensor_agents"] == [
        "city_defense_executor",
        "city_economy_executor",
        "city_growth_executor",
        "city_micro_executor",
        "economy",
        "engineer",
        "field_defense_executor",
        "governor",
        "military",
        "recon_executor",
        "settlement_executor",
        "worker_infrastructure_executor",
    ]
    assert {
        "threat_map",
        "settlement_planner",
        "defense_planner",
        "research_planner",
        "economy_planner",
        "city_plan",
        "interaction_budget",
    }.issubset(set(result["advisor_agents"]))


def test_agent_design_registry_matches_ownership_contract_roles():
    design_roles = set(AGENT_DESIGN_SPECS)
    contract_roles = set(ROLE_CONTRACTS)

    assert contract_roles.issubset(design_roles)
    for role, contract in ROLE_CONTRACTS.items():
        spec = AGENT_DESIGN_SPECS[role]
        if contract.may_emit_actions:
            assert set(contract.owns_ctrl_types).issubset(set(spec.freeciv_ctrl_types))
        else:
            assert spec.freeciv_ctrl_types == ()


def test_swarm_is_only_used_for_llm_agents_and_matches_runtime_specs():
    design_swarm_roles = {
        name for name, spec in AGENT_DESIGN_SPECS.items()
        if spec.swarm_mode != "none"
    }

    assert design_swarm_roles == set(SWARM_AGENT_SPECS)
    for name in design_swarm_roles:
        design = AGENT_DESIGN_SPECS[name]
        runtime = SWARM_AGENT_SPECS[name]
        assert design.agent_type.startswith("llm")
        assert set(runtime.tools).issubset(set(design.tools))
        assert set(runtime.subagents).issubset(set(design.subagents))


def test_design_matrix_is_serializable_and_contains_training_surfaces():
    matrix = design_matrix()
    text = json.dumps(matrix, sort_keys=True)

    assert "governor" in matrix
    assert "tensor_executor" in text
    assert all(spec["training_surface"] for spec in matrix.values())
    assert all(spec["effectiveness_test"] for spec in matrix.values())


def test_fixture_hybrid_trace_matches_agent_design_contracts(tmp_path):
    path = write_fixture_trace(tmp_path / "hybrid.jsonl", mode="government_hybrid")
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    audit = audit_trace_against_design(records)

    assert audit["ok"] is True
    assert set(audit["ctrl_types"]).issubset(set(ENV_CTRL_TYPES))
    assert audit["roles"]


def test_swarm_effectiveness_snapshot_flags_expected_llm_usage_only():
    metrics = {
        "swarm.agent.strategist": 1.0,
        "swarm.agent.diplomat": 2.0,
        "swarm.tool.foreign_relations": 2.0,
    }

    result = swarm_effectiveness_snapshot(metrics)

    assert result["ok"] is True
    assert result["tool_calls"] == 2.0
    assert result["unexpected_swarm_roles"] == []


def test_swarm_effectiveness_snapshot_rejects_tensor_swarm_usage():
    result = swarm_effectiveness_snapshot({
        "swarm.agent.governor": 1.0,
    })

    assert result["ok"] is False
    assert result["unexpected_swarm_roles"] == ["governor"]
