from civrealm.civ_team.arbiter import Proposal
from civrealm.civ_team.blackboard import TeamBlackboard
from civrealm.civ_team.interaction import DecisionSource
from civrealm.civ_team.architecture.source_governance import (
    SourceGovernance,
    action_complexity,
    model_repair,
)


def _proposal(ctrl_type, action_name, source, role_name="engineer"):
    return Proposal(
        role_name=role_name,
        ctrl_type=ctrl_type,
        actor_id=1,
        action_name=action_name,
        extra={"source": source},
    )


def test_action_complexity_marks_city_and_diplomacy_as_complex():
    assert action_complexity(_proposal("city", "produce Settlers", "heuristic")) == "complex"
    assert action_complexity(_proposal("dipl", "add_clause_Peace_1_0_1", "llm")) == "complex"
    assert action_complexity(_proposal("unit", "build road", "heuristic")) == "simple"


def test_prefer_model_keeps_model_proposals_when_complex_moves_exist():
    bb = TeamBlackboard()
    model = _proposal("city", "produce Settlers", DecisionSource.TENSOR_POLICY, "governor")
    heuristic_city = _proposal("city", "produce Granary", DecisionSource.HEURISTIC, "governor")
    heuristic_worker = _proposal("unit", "build road", DecisionSource.HEURISTIC, "engineer")

    kept = SourceGovernance("prefer_model").filter(
        [heuristic_city, heuristic_worker, model],
        bb,
    )

    assert kept == [model]
    assert bb.metrics["proposal.filtered_source.heuristic.complex_surface"] == 2.0


def test_prefer_model_allows_heuristics_on_simple_maintenance_only_turns():
    bb = TeamBlackboard()
    road = _proposal("unit", "build road", DecisionSource.HEURISTIC, "engineer")
    move = _proposal("unit", "move North", DecisionSource.HEURISTIC, "engineer")

    kept = SourceGovernance("prefer_model").filter([road, move], bb)

    assert kept == [road, move]
    assert bb.metrics["proposal.fallback_allowed.heuristic.simple_turn"] == 2.0


def test_prefer_model_allows_explicit_model_repair_fallbacks():
    bb = TeamBlackboard()
    tensor_unit = _proposal("unit", "move West", DecisionSource.TENSOR_POLICY, "engineer")
    repair_city = _proposal("city", "produce Granary", DecisionSource.HEURISTIC, "governor")
    repair_city.extra["model_repair"] = True

    kept = SourceGovernance("prefer_model").filter([repair_city, tensor_unit], bb)

    assert model_repair(repair_city) is True
    assert kept == [repair_city, tensor_unit]
    assert bb.metrics["proposal.fallback_allowed.heuristic.model_repair"] == 1.0


def test_model_only_filters_all_fallback_sources():
    bb = TeamBlackboard()
    tensor = _proposal("unit", "move North", DecisionSource.TENSOR_POLICY, "engineer")
    heuristic = _proposal("unit", "move South", DecisionSource.HEURISTIC, "engineer")

    kept = SourceGovernance("model_only").filter([heuristic, tensor], bb)

    assert kept == [tensor]
    assert bb.metrics["proposal.filtered_source.heuristic"] == 1.0
