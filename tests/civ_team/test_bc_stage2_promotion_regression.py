"""CI gate: protect a promoted Stage-2 BC checkpoint from silent regression."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


REPORT_PATHS = (
    Path("traces/training/bc_stage2_promotion_report.json"),
    Path("traces/training/bc/bc_stage2_promotion_report.json"),
)
MIN_MEAN_CITIES = 3.5
MIN_FOURTH_CITY_SEEDS = 1
MIN_WONDER_SEEDS = 1


def _report_path() -> Path:
    return next(path for path in REPORT_PATHS if path.exists())


@pytest.mark.skipif(not any(path.exists() for path in REPORT_PATHS),
                    reason="Stage-2 BC promotion report not present in this checkout")
def test_bc_stage2_promotion_hits_fourth_city_gate():
    payload = json.loads(_report_path().read_text(encoding="utf-8"))
    growth = payload.get("growth", {})
    candidate = growth.get("candidate", {})
    pairs = growth.get("pairs", [])

    assert payload.get("promote") is True, payload.get("reasons")
    if "checkpoint_promoted" in payload:
        assert payload.get("checkpoint_promoted") is True

    mean_cities = float(candidate.get("mean_own_city_count", 0.0))
    assert mean_cities >= MIN_MEAN_CITIES
    fourth_hits = sum(
        1 for pair in pairs
        if int(pair.get("candidate", {}).get("own_city_count", 0) or 0) >= 4
        or int(pair.get("candidate", {}).get("fourth_city_turn", 0) or 0) > 0
    )
    assert fourth_hits >= MIN_FOURTH_CITY_SEEDS


@pytest.mark.skipif(not any(path.exists() for path in REPORT_PATHS),
                    reason="Stage-2 BC promotion report not present in this checkout")
def test_bc_stage2_promotion_records_wonder_evidence_or_warning():
    payload = json.loads(_report_path().read_text(encoding="utf-8"))
    growth = payload.get("growth", {})
    pairs = growth.get("pairs", [])
    warnings = [str(item) for item in payload.get("warnings", [])]

    wonder_hits = sum(
        1 for pair in pairs
        if int(pair.get("candidate", {}).get("wonder_count", 0) or 0) >= 1
        or int(pair.get("candidate", {}).get("first_wonder_turn", 0) or 0) > 0
    )
    assert (
        wonder_hits >= MIN_WONDER_SEEDS
        or any("wonder_seed_hits" in warning for warning in warnings)
    )
