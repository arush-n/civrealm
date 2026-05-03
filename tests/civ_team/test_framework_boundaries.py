from pathlib import Path


CORE_LOOP_FILES = [
    "src/civrealm/civ_team/arbiter.py",
    "src/civrealm/civ_team/blackboard.py",
    "src/civrealm/civ_team/civ_team.py",
    "src/civrealm/civ_team/coordinator.py",
    "src/civrealm/civ_team/foreign_relations.py",
    "src/civrealm/civ_team/fusion.py",
    "src/civrealm/civ_team/interaction.py",
    "src/civrealm/civ_team/architecture/agent_design.py",
    "src/civrealm/civ_team/architecture/handoff.py",
    "src/civrealm/civ_team/architecture/information_flow.py",
    "src/civrealm/civ_team/architecture/ownership.py",
    "src/civrealm/civ_team/roles/advisors.py",
    "src/civrealm/civ_team/roles/diplomat.py",
    "src/civrealm/civ_team/roles/engineer.py",
    "src/civrealm/civ_team/roles/governor.py",
    "src/civrealm/civ_team/roles/military.py",
    "src/civrealm/civ_team/roles/science.py",
    "src/civrealm/civ_team/roles/strategist.py",
    "src/civrealm/civ_team/roles/utility.py",
]

HEAVY_AGENT_FRAMEWORK_IMPORTS = (
    "autogen",
    "crewai",
    "langchain",
    "langgraph",
    "semantic_kernel",
    "swarm",
)


def test_core_game_loop_has_no_heavy_agent_framework_dependency():
    repo = Path(__file__).resolve().parents[2]
    offenders = []

    for relative in CORE_LOOP_FILES:
        text = (repo / relative).read_text(encoding="utf-8").lower()
        for name in HEAVY_AGENT_FRAMEWORK_IMPORTS:
            if f"import {name}" in text or f"from {name}" in text:
                offenders.append((relative, name))

    assert offenders == []
