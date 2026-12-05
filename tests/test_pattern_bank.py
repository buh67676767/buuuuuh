"""Tests for the pattern bank (bucketing, aggregation, nearest-match lookup)
and the Pattern Match signal/backtest, using synthetic price data -- no
network required."""

from __future__ import annotations

import pandas as pd
import pytest

from src.pattern_bank import (
    bucket,
    build_cases_for_ticker,
    build_pattern_bank,
    lookup_pattern,
    pattern_match_signal,
)
from src.pattern_strategy import run_pattern_strategy_backtest
from src.signal_config import PatternMatchConfig, SignalStrategiesConfig
from src.signal_math import rolling_z_scores

# ---------------------------------------------------------------------------
# bucket()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "z,expected",
    [(0.49, 0), (0.5, 0), (0.51, 1), (-0.49, 0), (-1.5, -2), (2.0, 2), (-2.5, -2)],
)
def test_bucket_rounds_to_nearest_int(z, expected):
    assert bucket(z) == expected


# ---------------------------------------------------------------------------
# Case construction: a case's pattern must equal the 3 prior z-scores, and
# its outcome must equal that day's own z-score (rolling_z_scores applied
# one day later) -- these should never drift apart since the bank's whole
# premise is "pattern days + outcome day are just 4 consecutive z-scores."
# ---------------------------------------------------------------------------


def _oscillating_prices(n: int, seed_amplitude: float = 1.0) -> list[float]:
    import math
    return [100.0 + seed_amplitude * math.sin(i * 0.9) + 0.01 * i for i in range(n)]


def test_case_pattern_and_outcome_match_rolling_z_scores():
    prices = _oscillating_prices(40)
    idx = pd.bdate_range("2024-01-02", periods=len(prices))
    closes = pd.Series(prices, index=idx)

    cases = build_cases_for_ticker("TEST", closes, vol_window=20, pattern_days=3)
    z = rolling_z_scores(prices, vol_window=20)

    assert len(cases) > 0
    for case in cases:
        i = list(idx).index(case.date)
        assert case.pattern == tuple(bucket(v) for v in z[i - 3 : i])
        assert case.outcome_z == pytest.approx(z[i])


def test_case_construction_skips_insufficient_history():
    prices = [100.0] * 10  # fewer than vol_window + 1 + pattern_days = 24
    idx = pd.bdate_range("2024-01-02", periods=len(prices))
    cases = build_cases_for_ticker("TEST", pd.Series(prices, index=idx), vol_window=20, pattern_days=3)
    assert cases == []


# ---------------------------------------------------------------------------
# lookup_pattern: exact match vs. nearest-neighbor fallback
# ---------------------------------------------------------------------------


def _bank(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_lookup_exact_match_when_enough_samples():
    bank = _bank([
        {"p1": 1, "p2": -1, "p3": 0, "count": 50, "mean_outcome_z": 0.3, "std_outcome_z": 0.5, "mean_outcome_return": 0.01},
        {"p1": 2, "p2": 2, "p3": 2, "count": 5, "mean_outcome_z": 1.0, "std_outcome_z": 0.5, "mean_outcome_return": 0.02},
    ])
    match = lookup_pattern(bank, (1, -1, 0), min_matches=30)
    assert match["matched_exactly"] is True
    assert match["distance"] == 0
    assert match["count"] == 50
    assert match["mean_outcome_z"] == pytest.approx(0.3)


def test_lookup_falls_back_to_nearest_when_exact_has_too_few_samples():
    bank = _bank([
        {"p1": 1, "p2": -1, "p3": 0, "count": 5, "mean_outcome_z": 0.9, "std_outcome_z": 0.5, "mean_outcome_return": 0.05},
        {"p1": 1, "p2": -1, "p3": 1, "count": 40, "mean_outcome_z": 0.2, "std_outcome_z": 0.5, "mean_outcome_return": 0.01},
        {"p1": -3, "p2": -3, "p3": -3, "count": 100, "mean_outcome_z": -0.5, "std_outcome_z": 0.5, "mean_outcome_return": -0.03},
    ])
    match = lookup_pattern(bank, (1, -1, 0), min_matches=30)
    assert match["matched_exactly"] is False
    assert match["matched_pattern"] == (1, -1, 1)  # distance 1, closer than the far bucket
    assert match["distance"] == 1
    assert match["count"] == 40


def test_lookup_prefers_more_matches_on_distance_tie():
    bank = _bank([
        {"p1": 0, "p2": 0, "p3": 1, "count": 40, "mean_outcome_z": 0.2, "std_outcome_z": 0.5, "mean_outcome_return": 0.01},
        {"p1": 0, "p2": 0, "p3": -1, "count": 90, "mean_outcome_z": -0.1, "std_outcome_z": 0.5, "mean_outcome_return": -0.005},
    ])
    # target (0,0,0) is distance 1 from both candidates -- tie broken by count
    match = lookup_pattern(bank, (0, 0, 0), min_matches=30)
    assert match["matched_pattern"] == (0, 0, -1)
    assert match["count"] == 90


def test_lookup_returns_no_match_when_nothing_qualifies():
    bank = _bank([{"p1": 0, "p2": 0, "p3": 0, "count": 5, "mean_outcome_z": 0.1, "std_outcome_z": 0.5, "mean_outcome_return": 0.0}])
    match = lookup_pattern(bank, (0, 0, 0), min_matches=30)
    assert match["matched_pattern"] is None
    assert match["count"] == 0


def test_lookup_empty_bank():
    match = lookup_pattern(pd.DataFrame(columns=["p1", "p2", "p3", "count", "mean_outcome_z", "mean_outcome_return"]), (0, 0, 0), 30)
    assert match["matched_pattern"] is None
    assert match["count"] == 0


# ---------------------------------------------------------------------------
# build_pattern_bank: aggregation over several synthetic tickers
# ---------------------------------------------------------------------------


def test_build_pattern_bank_aggregates_across_universe(monkeypatch):
    prices_a = _oscillating_prices(60, seed_amplitude=1.0)
    prices_b = _oscillating_prices(60, seed_amplitude=1.5)
    idx = pd.bdate_range("2010-01-04", periods=60)

    def fake_load_ohlcv(ticker, start, end, interval):
        prices = prices_a if ticker == "AAA" else prices_b
        return pd.DataFrame(
            {"open": prices, "high": prices, "low": prices, "close": prices, "volume": [1000] * len(prices)},
            index=idx,
        )

    monkeypatch.setattr("src.pattern_bank.load_ohlcv", fake_load_ohlcv)

    cases_df, bank_df = build_pattern_bank(["AAA", "BBB"], "2010-01-04", "2010-03-26", vol_window=20, pattern_days=3)

    assert not cases_df.empty
    assert set(cases_df["ticker"].unique()) == {"AAA", "BBB"}
    assert not bank_df.empty
    # Every case's pattern must appear in the aggregated bank with a matching count.
    counts = cases_df.groupby(["p1", "p2", "p3"]).size()
    for (p1, p2, p3), n in counts.items():
        row = bank_df[(bank_df.p1 == p1) & (bank_df.p2 == p2) & (bank_df.p3 == p3)].iloc[0]
        assert row["count"] == n


def test_build_pattern_bank_skips_failing_ticker(monkeypatch):
    def fake_load_ohlcv(ticker, start, end, interval):
        if ticker == "BAD":
            raise ValueError("no data")
        prices = _oscillating_prices(60)
        idx = pd.bdate_range("2010-01-04", periods=60)
        return pd.DataFrame(
            {"open": prices, "high": prices, "low": prices, "close": prices, "volume": [1000] * len(prices)},
            index=idx,
        )

    monkeypatch.setattr("src.pattern_bank.load_ohlcv", fake_load_ohlcv)
    results = []
    cases_df, _bank_df = build_pattern_bank(
        ["GOOD", "BAD"], "2010-01-04", "2010-03-26", vol_window=20, pattern_days=3,
        on_ticker_done=lambda t, n, e: results.append((t, n, e)),
    )
    assert ("BAD", 0, "no data") in results
    assert all(t == "GOOD" for t in cases_df["ticker"].unique())


# ---------------------------------------------------------------------------
# pattern_match_signal: end-to-end signal decision
# ---------------------------------------------------------------------------


def test_pattern_match_signal_buys_on_strong_positive_forecast():
    prices = _oscillating_prices(30)
    bank = _bank([{"p1": p1, "p2": p2, "p3": p3, "count": 100, "mean_outcome_z": 0.5, "std_outcome_z": 0.5, "mean_outcome_return": 0.01}
                  for p1 in range(-2, 3) for p2 in range(-2, 3) for p3 in range(-2, 3)])
    result = pattern_match_signal(prices, bank, vol_window=20, pattern_days=3, up_threshold=0.1, down_threshold=-0.1, min_matches=30)
    assert result["signal"] == "BUY"
    assert result["forecast_z"] == pytest.approx(0.5)


def test_pattern_match_signal_none_when_not_enough_matches():
    prices = _oscillating_prices(30)
    bank = _bank([{"p1": p1, "p2": p2, "p3": p3, "count": 5, "mean_outcome_z": 5.0, "std_outcome_z": 0.5, "mean_outcome_return": 0.1}
                  for p1 in range(-2, 3) for p2 in range(-2, 3) for p3 in range(-2, 3)])
    result = pattern_match_signal(prices, bank, vol_window=20, pattern_days=3, min_matches=30)
    assert result["signal"] == "NONE"
    assert result["reason"] == "no historical bucket with enough matches"


def test_pattern_match_signal_insufficient_history():
    result = pattern_match_signal([100.0] * 10, pd.DataFrame(columns=["p1", "p2", "p3", "count"]))
    assert result["signal"] == "NONE"
    assert "need at least" in result["reason"]


# ---------------------------------------------------------------------------
# run_pattern_strategy_backtest: orchestration with a synthetic bank/universe
# ---------------------------------------------------------------------------


def test_pattern_strategy_backtest_runs_and_respects_dry_run(monkeypatch):
    prices = _oscillating_prices(60)
    idx = pd.bdate_range("2024-01-02", periods=60)
    df = pd.DataFrame(
        {"open": prices, "high": prices, "low": prices, "close": prices, "volume": [1000] * len(prices)}, index=idx
    )
    monkeypatch.setattr("src.pattern_strategy.load_ohlcv", lambda ticker, start, end, interval: df)

    bank = pd.DataFrame(
        [{"p1": p1, "p2": p2, "p3": p3, "count": 100, "mean_outcome_z": 0.5, "std_outcome_z": 0.5, "mean_outcome_return": 0.01}
         for p1 in range(-3, 4) for p2 in range(-3, 4) for p3 in range(-3, 4)]
    )

    config = SignalStrategiesConfig(
        universe=["TEST"], pattern_match=PatternMatchConfig(enabled=True, capital=10_000, up_threshold=0.1, down_threshold=-0.1, min_matches=30),
    )
    result = run_pattern_strategy_backtest("2024-01-02", "2024-03-25", bank, config=config)
    assert len(result.trades) > 0
    assert all(t.signal == "BUY" for t in result.trades)  # every bucket forecasts +0.5 in this fixture

    dry = run_pattern_strategy_backtest("2024-01-02", "2024-03-25", bank, config=config, dry_run=True)
    assert dry.trades == []
    assert (dry.equity_curve == dry.initial_cash).all()


def test_pattern_strategy_disabled_raises():
    config = SignalStrategiesConfig(pattern_match=PatternMatchConfig(enabled=False))
    with pytest.raises(ValueError):
        run_pattern_strategy_backtest("2024-01-02", "2024-03-25", pd.DataFrame(), config=config)
