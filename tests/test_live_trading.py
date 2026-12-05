"""Tests for the pure rebalancing-sizing logic in src/live_trading.py.

No network/API calls here -- `compute_rebalance_order` takes plain numbers
and returns an order request (or None), so it's tested the same way as any
other strategy sizing logic in this repo."""

import json

import pytest
from alpaca.trading.enums import OrderSide

from src.live_trading import compute_rebalance_order, load_or_init_entry_date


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


def test_entry_date_is_created_on_first_call(tmp_path):
    state_path = tmp_path / "colossus_live_state.json"
    entry_date = load_or_init_entry_date("SPY", state_path=state_path)
    assert state_path.exists()
    assert json.loads(state_path.read_text()) == {"SPY": entry_date}


def test_entry_date_is_stable_across_calls(tmp_path):
    # The whole point of persisting it: a second call (e.g. the next day's
    # scheduled run) must return the SAME anchor date, not today's date
    # again, or the ratchet's "since the start of the trial" would reset
    # every single day.
    state_path = tmp_path / "colossus_live_state.json"
    first = load_or_init_entry_date("SPY", state_path=state_path)
    second = load_or_init_entry_date("SPY", state_path=state_path)
    assert first == second


def test_entry_date_is_tracked_per_symbol(tmp_path):
    state_path = tmp_path / "colossus_live_state.json"
    load_or_init_entry_date("SPY", state_path=state_path)
    load_or_init_entry_date("QQQ", state_path=state_path)
    state = json.loads(state_path.read_text())
    assert set(state.keys()) == {"SPY", "QQQ"}
