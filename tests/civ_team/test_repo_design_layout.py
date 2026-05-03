from pathlib import Path
import re


REPO = Path(__file__).resolve().parents[2]


def test_civ_team_architecture_contracts_live_in_architecture_package():
    package = REPO / "src" / "civrealm" / "civ_team" / "architecture"
    expected = {
        "__init__.py",
        "README.md",
        "THEORY.md",
        "agent_design.py",
        "handoff.py",
        "information_flow.py",
        "ownership.py",
    }

    assert expected.issubset({path.name for path in package.iterdir()})


def test_runtime_subpackages_have_targeted_readmes():
    root = REPO / "src" / "civrealm" / "civ_team"
    for relative in ["architecture", "roles", "envs", "train", "runtime"]:
        readme = root / relative / "README.md"
        assert readme.exists()
        text = readme.read_text(encoding="utf-8")
        assert len(text.splitlines()) >= 5


def test_runtime_boundary_map_has_nested_readmes():
    runtime = REPO / "src" / "civrealm" / "civ_team" / "runtime"
    expected = {
        "control_loop",
        "shared_state",
        "entrypoints",
        "observability",
        "domain_model",
    }

    assert expected.issubset({path.name for path in runtime.iterdir() if path.is_dir()})
    for name in expected:
        readme = runtime / name / "README.md"
        assert readme.exists()
        text = readme.read_text(encoding="utf-8")
        assert "Current implementation files" in text
        assert len(text.splitlines()) >= 8


def test_government_and_role_subtrees_have_boundary_readmes():
    root = REPO / "src" / "civrealm" / "civ_team"
    expected = {
        "government": {
            "cabinet",
            "context",
            "delegation_rules",
            "authority",
            "society",
        },
        "roles": {
            "brains",
            "executors",
            "advisor_docs",
        },
    }

    for parent, children in expected.items():
        parent_dir = root / parent
        assert children.issubset({
            path.name for path in parent_dir.iterdir() if path.is_dir()
        })
        for child in children:
            readme = parent_dir / child / "README.md"
            assert readme.exists()
            assert len(readme.read_text(encoding="utf-8").splitlines()) >= 6


def test_advanced_materials_are_grouped_by_boundary():
    docs = REPO / "docs" / "advanced_materials" / "civ_team"
    for relative in ["architecture", "runtime", "training", "validation"]:
        readme = docs / relative / "README.md"
        assert readme.exists()
        assert readme.read_text(encoding="utf-8").strip()


def test_low_risk_runtime_utilities_have_compatibility_wrappers():
    root = REPO / "src" / "civrealm" / "civ_team"
    wrappers = {
        "narration.py": "runtime.observability.narration",
        "smoke_validator.py": "runtime.observability.smoke_validator",
        "state_summary.py": "runtime.domain_model.state_summary",
    }

    for filename, canonical_import in wrappers.items():
        text = (root / filename).read_text(encoding="utf-8")
        assert "Compatibility" in text
        assert canonical_import in text

    assert (root / "runtime" / "observability" / "narration.py").exists()
    assert (root / "runtime" / "observability" / "smoke_validator.py").exists()
    assert (root / "runtime" / "domain_model" / "state_summary.py").exists()


def test_source_trace_defaults_use_categorized_trace_directories():
    source_root = REPO / "src" / "civrealm" / "civ_team"
    flat_trace = re.compile(r"traces[/\\][^/\\\"'` ]+\.(?:jsonl|json|log|err|ps1)")
    offenders: list[str] = []

    for path in source_root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for match in flat_trace.finditer(text):
            offenders.append(f"{path.relative_to(REPO)}:{match.group(0)}")

    assert offenders == []
