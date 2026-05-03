import ast
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "civrealm" / "civ_team"


def test_civ_team_source_files_have_module_purpose_docstrings():
    missing = []
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        doc = ast.get_docstring(tree)
        if not doc or not doc.strip():
            missing.append(rel)

    assert missing == []


def test_civ_team_has_no_generated_python_artifacts_checked_in():
    import subprocess

    result = subprocess.run(
        ["git", "ls-files", "src/civrealm/civ_team"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    )
    generated = [
        line for line in result.stdout.splitlines()
        if "__pycache__/" in line or line.endswith((".pyc", ".pyo"))
    ]

    assert sorted(generated) == []


def test_civ_team_large_modules_stay_architecturally_named():
    """Big files are allowed, but their names must describe a real boundary."""
    allowed_large_modules = {
        "src/civrealm/civ_team/architecture/agent_design.py",
        "src/civrealm/civ_team/architecture/council_router.py",
        "src/civrealm/civ_team/architecture/ecosystem.py",
        "src/civrealm/civ_team/architecture/handoff.py",
        "src/civrealm/civ_team/architecture/information_flow.py",
        "src/civrealm/civ_team/architecture/ownership.py",
        "src/civrealm/civ_team/benchmarks/scenarios.py",
        "src/civrealm/civ_team/foreign_relations.py",
        "src/civrealm/civ_team/roles/advisors.py",
        "src/civrealm/civ_team/blackboard.py",
        "src/civrealm/civ_team/civ_team.py",
        "src/civrealm/civ_team/envs/custom_minigames.py",
        "src/civrealm/civ_team/envs/extracted_freeciv.py",
        "src/civrealm/civ_team/envs/civ_arena.py",
        "src/civrealm/civ_team/envs/quest_action_proxy.py",
        "src/civrealm/civ_team/fusion.py",
        "src/civrealm/civ_team/government/context_splitter.py",
        "src/civrealm/civ_team/government/delegation.py",
        "src/civrealm/civ_team/government/orchestrator.py",
        "src/civrealm/civ_team/government/review.py",
        "src/civrealm/civ_team/knowledge/freeciv_manual.py",
        "src/civrealm/civ_team/llm/diplomat_adapter.py",
        "src/civrealm/civ_team/llm/memory_reflector.py",
        "src/civrealm/civ_team/llm/science_adapter.py",
        "src/civrealm/civ_team/llm/swarm_runtime.py",
        "src/civrealm/civ_team/llm/tools.py",
        "src/civrealm/civ_team/memory.py",
            "src/civrealm/civ_team/nn/command_policy.py",
            "src/civrealm/civ_team/nn/goal_conditioning.py",
            "src/civrealm/civ_team/roles/diplomat.py",
            "src/civrealm/civ_team/roles/governor.py",
            "src/civrealm/civ_team/roles/executors/city_safety.py",
            "src/civrealm/civ_team/roles/executors/settlement_route.py",
            "src/civrealm/civ_team/roles/spatial_memory.py",
            "src/civrealm/civ_team/run_team.py",
        "src/civrealm/civ_team/strategy/emergent.py",
        "src/civrealm/civ_team/strategy/early_game.py",
        "src/civrealm/civ_team/strategy/environment_explainer.py",
        "src/civrealm/civ_team/strategy/decision_context.py",
        "src/civrealm/civ_team/strategy/task_board.py",
        "src/civrealm/civ_team/train/trace_dataset.py",
        "src/civrealm/civ_team/train/hierarchy.py",
        "src/civrealm/civ_team/train/interaction_audit.py",
        "src/civrealm/civ_team/train/arena_executor.py",
        "src/civrealm/civ_team/train/arena_preference_prior.py",
        "src/civrealm/civ_team/train/behavior_clone_executor.py",
        "src/civrealm/civ_team/train/city_timing_traces.py",
        "src/civrealm/civ_team/train/expansion_timing_traces.py",
        "src/civrealm/civ_team/train/delegation.py",
        "src/civrealm/civ_team/train/joint_tiny_train.py",
        "src/civrealm/civ_team/train/llm_feedback.py",
        "src/civrealm/civ_team/train/ppo.py",
        "src/civrealm/civ_team/train/promotion.py",
            "src/civrealm/civ_team/validation/e2e_matrix.py",
            "src/civrealm/civ_team/validation/engineer_settlement_probe.py",
            "src/civrealm/civ_team/validation/governor_growth_probe.py",
            "src/civrealm/civ_team/validation/live_multiciv.py",
            "src/civrealm/civ_team/validation/llm_layer_probe.py",
                "src/civrealm/civ_team/validation/llm_optimization_profile.py",
                    "src/civrealm/civ_team/validation/proof_suite.py",
                "src/civrealm/civ_team/validation/queued_settler_replay_probe.py",
                "src/civrealm/civ_team/validation/stage2_bc_benchmark.py",
                "src/civrealm/civ_team/validation/strategic_divergence_benchmark.py",
        "src/civrealm/civ_team/validation/system_flaw_audit.py",
        "src/civrealm/civ_team/validation/thought_log.py",
        "src/civrealm/civ_team/validation/workflow_learning.py",
        "src/civrealm/civ_team/validation/workflow_scenarios.py",
        "src/civrealm/civ_team/train/workflow_memory.py",
    }
    large = []
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        if line_count > 200:
            large.append(rel)

    assert set(large).issubset(allowed_large_modules)
