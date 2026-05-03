"""CI gate: protect the promoted BC checkpoint's city-growth metrics from silent regression.

Locks in the result of the live third-city BC promotion. If a future re-run of
the promotion pipeline produces weaker numbers, this test fails before the new
checkpoint can be promoted into the default slot.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


REPORT_PATH = Path("traces/training/bc_third_city_promotion_report.json")
MIN_MEAN_CITIES = 2.0
MIN_SEEDS_PASSING = 2  # at least 2 of 3 seeds must hit third city
MIN_MEAN_UNITS = 5.0


@pytest.mark.skipif(not REPORT_PATH.exists(),
                    reason="BC promotion report not present in this checkout")
def test_bc_third_city_promotion_meets_gate():
    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    candidate = payload.get("growth", {}).get("candidate", {})

    assert payload.get("promote") is True, payload.get("reasons")
    assert payload.get("checkpoint_promoted") is True

    mean_cities = float(candidate.get("mean_own_city_count", 0.0))
    mean_units = float(candidate.get("mean_own_unit_count", 0.0))
    assert mean_cities >= MIN_MEAN_CITIES, (
        f"BC checkpoint regressed: mean_own_city_count={mean_cities} "
        f"< gate {MIN_MEAN_CITIES}"
    )
    assert mean_units >= MIN_MEAN_UNITS, (
        f"BC checkpoint regressed: mean_own_unit_count={mean_units} "
        f"< gate {MIN_MEAN_UNITS}"
    )

    pairs = payload.get("growth", {}).get("pairs", [])
    third_city_hits = sum(
        1 for pair in pairs
        if int(pair.get("candidate", {}).get("own_city_count", 0)) >= 3
    )
    assert third_city_hits >= MIN_SEEDS_PASSING, (
        f"BC checkpoint regressed: only {third_city_hits} of {len(pairs)} seeds "
        f"reached third city; require >= {MIN_SEEDS_PASSING}"
    )


@pytest.mark.skipif(not REPORT_PATH.exists(),
                    reason="BC promotion report not present in this checkout")
def test_bc_promotion_beats_baseline():
    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    growth = payload.get("growth", {})
    baseline = growth.get("baseline", {})
    candidate = growth.get("candidate", {})

    baseline_cities = float(baseline.get("mean_own_city_count", 0.0))
    candidate_cities = float(candidate.get("mean_own_city_count", 0.0))
    assert candidate_cities > baseline_cities, (
        f"candidate {candidate_cities} did not improve over baseline {baseline_cities}"
    )
