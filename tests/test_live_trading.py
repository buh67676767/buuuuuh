"""Tests for the pure rebalancing-sizing logic in src/live_trading.py.

No network/API calls here -- `compute_rebalance_order` takes plain numbers
and returns an order request (or None), so it's tested the same way as any
other strategy sizing logic in this repo."""

import pytest
from alpaca.trading.enums import OrderSide

from src.live_trading import compute_rebalance_order


def test_buys_up_to_target_when_underinvested():
    # $0 held, $10,000 equity, leverage 1.5 -> should buy $15,000 notional.
    order = compute_rebalance_order(
        equity=10_000, current_value=0, symbol="SPY", leverage=1.5, rebalance_band=0.05
    )
    assert order is not None
    assert order.side == OrderSide.BUY
    assert order.notional == pytest.approx(15_000)
    assert order.symbol == "SPY"


def test_sells_down_to_target_when_overinvested():
    # Already holding more than 1.5x equity (e.g. price ran up) -> trims back down.
    order = compute_rebalance_order(
        equity=10_000, current_value=17_000, symbol="SPY", leverage=1.5, rebalance_band=0.05
    )
    assert order is not None
    assert order.side == OrderSide.SELL
    assert order.notional == pytest.approx(2_000)


def test_skips_rebalancing_within_band():
    # Target is $15,000; held $14,800 is only 2% off equity -- under the 5% band.
    order = compute_rebalance_order(
        equity=10_000, current_value=14_800, symbol="SPY", leverage=1.5, rebalance_band=0.05
    )
    assert order is None


def test_rebalances_once_drift_exceeds_band():
    # Target is $15,000; held $14,000 is 10% off equity -- over the 5% band.
    order = compute_rebalance_order(
        equity=10_000, current_value=14_000, symbol="SPY", leverage=1.5, rebalance_band=0.05
    )
    assert order is not None
    assert order.side == OrderSide.BUY
    assert order.notional == pytest.approx(1_000)


def test_handles_zero_or_negative_equity_without_erroring():
    assert compute_rebalance_order(equity=0, current_value=0, symbol="SPY", leverage=1.5, rebalance_band=0.05) is None
    assert compute_rebalance_order(equity=-500, current_value=0, symbol="SPY", leverage=1.5, rebalance_band=0.05) is None
