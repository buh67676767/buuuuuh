"""Runs every case in tests/data/strategy_test_cases.json (from the strategy
handoff package) through src.signal_math and checks the expected values to
within 1e-6, per the package's own tolerance note."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.signal_math import gap_rebound_signal, whipsaw_fade_signal

CASES_PATH = Path(__file__).resolve().parent / "data" / "strategy_test_cases.json"
CASES = json.loads(CASES_PATH.read_text(encoding="utf-8"))

NUMERIC_FIELDS_GAP = ["gap", "vol", "z_gap"]
NUMERIC_FIELDS_WHIPSAW = ["return_yesterday", "return_today", "z_yesterday", "z_today"]


@pytest.mark.parametrize("case", CASES["gap_rebound"], ids=[c["description"] for c in CASES["gap_rebound"]])
def test_gap_rebound_matches_reference(case):
    result = gap_rebound_signal(case["closes_oldest_first"], case["today_open"])
    expected = case["expected"]
    assert result["signal"] == expected["signal"]
    for field in NUMERIC_FIELDS_GAP:
        assert result[field] == pytest.approx(expected[field], abs=1e-6), field


@pytest.mark.parametrize("case", CASES["whipsaw_fade"], ids=[c["description"] for c in CASES["whipsaw_fade"]])
def test_whipsaw_fade_matches_reference(case):
    result = whipsaw_fade_signal(case["closes_oldest_first"])
    expected = case["expected"]
    assert result["signal"] == expected["signal"]
    for field in NUMERIC_FIELDS_WHIPSAW:
        assert result[field] == pytest.approx(expected[field], abs=1e-6), field
