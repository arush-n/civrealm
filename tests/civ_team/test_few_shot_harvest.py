import json

from civrealm.civ_team.llm.few_shot_harvest import (
    FewShotHarvestConfig,
    harvest_few_shots,
)
from civrealm.civ_team.llm.few_shot_bank import FewShotBank


def test_few_shot_harvest_writes_bank_format(tmp_path):
    trace = tmp_path / "candidate_actions.jsonl"
    report = tmp_path / "candidate.json"
    out = tmp_path / "strategist.jsonl"
    row = {
        "type": "action",
        "turn": 5,
        "goal": {
            "expansion": 0.6,
            "military": 0.1,
            "tech": 0.2,
            "diplomacy": 0.1,
            "tech_focus": ["Pottery"],
            "build_focus": ["Settlers"],
            "stance": {},
            "notes": "safe expansion",
        },
        "opening_plan": {"state": {"phase": "bootstrap", "cities": 2}},
        "fronts": {"max_threat": 0.0},
    }
    trace.write_text(json.dumps(row) + "\n", encoding="utf-8")
    report.write_text(json.dumps({
        "growth": {
            "pairs": [{
                "candidate": {"own_city_count": 3, "turn_end": 20},
                "candidate_path": str(report),
            }],
        },
    }), encoding="utf-8")

    summary = harvest_few_shots(FewShotHarvestConfig(
        reports=(str(report),),
        out=str(out),
        max_examples=3,
    ))
    bank = FewShotBank.from_path(out)

    assert summary["examples"] == 1
    assert bank.examples[0].phase == "bootstrap"
    assert bank.examples[0].cities_bucket == 2
    assert bank.examples[0].goal["build_focus"] == ["Settlers"]


def test_few_shot_bank_can_be_disabled_by_env(monkeypatch, tmp_path):
    bank_path = tmp_path / "strategist.jsonl"
    bank_path.write_text(json.dumps({
        "phase": "bootstrap",
        "contact": False,
        "cities_bucket": 1,
        "goal": {"expansion": 0.6},
        "outcome": "reached_3_cities",
    }) + "\n", encoding="utf-8")

    monkeypatch.setenv("CIVTEAM_FEW_SHOT_BANK", str(bank_path))
    assert len(FewShotBank.from_env().examples) == 1

    monkeypatch.setenv("CIVTEAM_FEW_SHOT_BANK", "off")
    assert FewShotBank.from_env().examples == []
