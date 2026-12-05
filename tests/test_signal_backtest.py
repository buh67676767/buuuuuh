"""Tests for the signal strategy config, position sizing, and backtest
orchestration (signal math itself is covered by test_signal_math.py)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.signal_backtest import (
    allocate_position_dollars,
    run_gap_rebound_backtest,
    run_whipsaw_fade_backtest,
)
from src.signal_config import (
    GapReboundConfig,
    SignalStrategiesConfig,
    WhipsawFadeConfig,
    load_signal_strategies_config,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_config_defaults_match_spec_section_5(tmp_path):
    # No settings.yaml at all -> every default from STRATEGY_SPEC.md section 5.
    config = load_signal_strategies_config(path=tmp_path / "missing.yaml")
    assert config.vol_window == 20
    assert config.max_position_fraction == 0.25
    assert config.gap_rebound.enabled is True
    assert config.gap_rebound.z_threshold == -1.0
    assert config.whipsaw_fade.enabled is True
    assert config.whipsaw_fade.down_threshold == -1.0
    assert config.whipsaw_fade.up_threshold == 1.0
    assert config.whipsaw_fade.decision_time_et == "15:50"
    assert len(config.universe) > 0


def test_config_overrides_are_applied(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text(
        """
signal_strategies:
  universe: ["AAPL", "MSFT"]
  vol_window: 30
  max_position_fraction: 1.0
  gap_rebound:
    enabled: false
    capital: 5000
    z_threshold: -1.5
  whipsaw_fade:
    enabled: false
    capital: 7000
    down_threshold: -2.0
    up_threshold: 2.0
""",
        encoding="utf-8",
    )
    config = load_signal_strategies_config(path=path)
    assert config.universe == ["AAPL", "MSFT"]
    assert config.vol_window == 30
    assert config.max_position_fraction == 1.0
    assert config.gap_rebound.enabled is False
    assert config.gap_rebound.capital == 5000
    assert config.gap_rebound.z_threshold == -1.5
    assert config.whipsaw_fade.enabled is False
    assert config.whipsaw_fade.down_threshold == -2.0
    assert config.whipsaw_fade.up_threshold == 2.0


def test_each_strategy_independently_togglable():
    config = SignalStrategiesConfig(
        gap_rebound=GapReboundConfig(enabled=True),
        whipsaw_fade=WhipsawFadeConfig(enabled=False),
    )
    assert config.gap_rebound.enabled and not config.whipsaw_fade.enabled


# ---------------------------------------------------------------------------
# Position sizing (STRATEGY_SPEC.md section 4)
# ---------------------------------------------------------------------------


def test_allocate_position_dollars_caps_concentration():
    # 1 signal, default cap 0.25 -> capped, not all-in.
    assert allocate_position_dollars(1, 10_000, 0.25) == pytest.approx(2_500)
    # >=4 signals, default cap 0.25 -> no cap needed, equal split uses it all.
    assert allocate_position_dollars(5, 10_000, 0.25) == pytest.approx(2_000)
    total = 5 * allocate_position_dollars(5, 10_000, 0.25)
    assert total == pytest.approx(10_000)
    # 2 signals -> some cash left idle.
    assert allocate_position_dollars(2, 10_000, 0.25) == pytest.approx(2_500)


def test_max_position_fraction_1_reproduces_backtest_behaviour():
    # Spec: max_position_fraction = 1.0 means one signal gets 100% of capital.
    assert allocate_position_dollars(1, 10_000, 1.0) == pytest.approx(10_000)


def test_allocate_position_dollars_no_signals():
    assert allocate_position_dollars(0, 10_000, 0.25) == 0.0


# ---------------------------------------------------------------------------
# Backtest orchestration, with synthetic (not downloaded) price data
# ---------------------------------------------------------------------------


def _make_df(closes: list[float], opens: list[float] | None = None, start="2024-01-02") -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(closes))
    opens = opens if opens is not None else closes
    return pd.DataFrame(
        {"open": opens, "high": closes, "low": closes, "close": closes, "volume": [1_000] * len(closes)},
        index=idx,
    )


def _oscillating_baseline(n: int) -> list[float]:
    """Small (~1%) daily moves -- enough history to give nonzero volatility,
    unlike a flat price series (which would always skip as zero-vol)."""
    return [100.0 + (1.0 if i % 2 == 0 else -1.0) for i in range(n)]


def test_gap_rebound_backtest_runs_on_synthetic_data(monkeypatch):
    # 24 days of small oscillation (nonzero vol); yesterday's close is the last
    # of those, then a sharp gap-down open today -> one BUY.
    history = _oscillating_baseline(24)
    yesterday_close = history[-1]
    today_open = yesterday_close * 0.8  # gaps down ~20%
    today_close = yesterday_close  # flat vs. yesterday, for a simple expected P&L

    closes = history + [today_close]
    opens = history + [today_open]  # opens on prior days are unused by the signal
    df = _make_df(closes, opens)

    monkeypatch.setattr("src.signal_backtest.load_ohlcv", lambda ticker, start, end, interval: df)

    config = SignalStrategiesConfig(
        universe=["TEST"],
        gap_rebound=GapReboundConfig(enabled=True, capital=10_000, z_threshold=-1.0),
    )
    result = run_gap_rebound_backtest("2024-01-02", "2024-02-10", config=config)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.ticker == "TEST"
    assert trade.entry_price == pytest.approx(today_open)
    assert trade.exit_price == pytest.approx(today_close)
    assert trade.gross_pnl > 0  # bought low, exits flat at yesterday's close -> profit
    assert result.equity_curve.iloc[-1] > result.initial_cash


def test_gap_rebound_disabled_raises(monkeypatch):
    config = SignalStrategiesConfig(gap_rebound=GapReboundConfig(enabled=False))
    with pytest.raises(ValueError):
        run_gap_rebound_backtest("2024-01-02", "2024-02-10", config=config)


def test_dry_run_computes_signals_without_simulating_trades(monkeypatch):
    # Same setup as the BUY test above -- a real signal fires, but dry-run
    # must still not simulate or record any trade.
    history = _oscillating_baseline(24)
    today_open = history[-1] * 0.8
    closes = history + [history[-1]]
    opens = history + [today_open]
    df = _make_df(closes, opens)
    monkeypatch.setattr("src.signal_backtest.load_ohlcv", lambda ticker, start, end, interval: df)

    config = SignalStrategiesConfig(universe=["TEST"], gap_rebound=GapReboundConfig(enabled=True, capital=10_000))
    result = run_gap_rebound_backtest("2024-01-02", "2024-02-10", config=config, dry_run=True)

    assert result.dry_run is True
    assert any(s["signals"] > 0 for s in result.daily_summaries)  # a real signal was computed...
    assert result.trades == []  # ...but never simulated
    assert (result.equity_curve == result.initial_cash).all()  # equity never moves


def test_not_enough_history_skips_ticker(monkeypatch):
    df = _make_df([100.0] * 10)  # fewer than vol_window + 1 = 21 closes
    monkeypatch.setattr("src.signal_backtest.load_ohlcv", lambda ticker, start, end, interval: df)

    config = SignalStrategiesConfig(universe=["TEST"])
    result = run_gap_rebound_backtest("2024-01-02", "2024-02-10", config=config)

    assert result.trades == []
    assert len(result.equity_curve) == 0


def test_zero_volatility_skips_ticker(monkeypatch):
    # Every close identical -> zero volatility -> no signal even with a "gap".
    closes = [100.0] * 25
    opens = [100.0] * 24 + [80.0]
    df = _make_df(closes, opens)
    monkeypatch.setattr("src.signal_backtest.load_ohlcv", lambda ticker, start, end, interval: df)

    config = SignalStrategiesConfig(universe=["TEST"])
    result = run_gap_rebound_backtest("2024-01-02", "2024-02-10", config=config)

    assert result.trades == []


def test_whipsaw_fade_opens_and_closes_next_day(monkeypatch):
    # ~27 days of small oscillation (nonzero vol both windows), then a big
    # down day, a big up day (-> SHORT at that close), then a trailing day
    # whose close is the cover price the next trading day.
    history = _oscillating_baseline(27)
    big_down = history[-1] * 0.85
    big_up = big_down * 1.14
    trailing = big_up * 0.98
    closes = history + [big_down, big_up, trailing]
    df = _make_df(closes)
    monkeypatch.setattr("src.signal_backtest.load_ohlcv", lambda ticker, start, end, interval: df)

    config = SignalStrategiesConfig(
        universe=["TEST"], whipsaw_fade=WhipsawFadeConfig(enabled=True, capital=10_000),
    )
    result = run_whipsaw_fade_backtest("2024-01-02", "2024-03-01", config=config)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.signal == "SHORT"
    assert trade.entry_price == pytest.approx(big_up)
    assert trade.exit_price == pytest.approx(trailing)
    assert trade.exit_date > trade.date  # held exactly one night
    assert trade.gross_pnl > 0  # shorted at big_up, covered lower at trailing -> profit


def test_whipsaw_fade_disabled_raises():
    config = SignalStrategiesConfig(whipsaw_fade=WhipsawFadeConfig(enabled=False))
    with pytest.raises(ValueError):
        run_whipsaw_fade_backtest("2024-01-02", "2024-02-10", config=config)


def test_daily_summary_logged_every_day(monkeypatch):
    closes = [100.0] * 24 + [100.0]
    opens = [100.0] * 24 + [80.0]
    df = _make_df(closes, opens)
    monkeypatch.setattr("src.signal_backtest.load_ohlcv", lambda ticker, start, end, interval: df)

    config = SignalStrategiesConfig(universe=["TEST"])
    result = run_gap_rebound_backtest("2024-01-02", "2024-02-10", config=config)

    assert len(result.daily_summaries) == len(result.equity_curve)
    assert all("checked" in s and "signals" in s and "trades" in s and "skip_reasons" in s for s in result.daily_summaries)
