"""Tests for the vol-targeting / momentum / mean-reversion strategies added
during the pre-2020 "beat the average hedge fund" research pass (see
docs/vol_target_research.md)."""

import numpy as np
import pandas as pd
import pytest

from src.strategies import (
    Colossus,
    Ensemble,
    Juggernaut,
    TimeSeriesMomentum,
    TrendVolTarget,
    VolTargetBuyHold,
    ZScoreMeanReversion,
)


def make_price_series(prices):
    idx = pd.date_range("2020-01-01", periods=len(prices), freq="D")
    return pd.DataFrame(
        {
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": [1000] * len(prices),
        },
        index=idx,
    )


def test_voltarget_buyhold_caps_at_max_leverage_when_calm():
    # Dead flat (zero realized vol) -> target_vol / 0 -> leverage should clip to the cap.
    prices = [100.0] * 40
    df = make_price_series(prices)
    strat = VolTargetBuyHold(target_vol=0.12, vol_window=20, max_leverage=1.5)
    signals = strat.generate_signals(df)
    assert signals.iloc[-1] == pytest.approx(1.5)


def test_voltarget_buyhold_delevers_when_volatile():
    # A calm stretch, then a visibly choppier stretch -- leverage should drop
    # once the rolling window is dominated by the choppy bars.
    calm = [100.0 + 0.01 * i for i in range(30)]
    choppy = []
    p = calm[-1]
    for i in range(30):
        p *= 1.05 if i % 2 == 0 else 1 / 1.05
        choppy.append(p)
    df = make_price_series(calm + choppy)
    strat = VolTargetBuyHold(target_vol=0.12, vol_window=20, max_leverage=3.0)
    signals = strat.generate_signals(df)
    assert signals.iloc[29] > signals.iloc[-1]  # calm-period leverage > choppy-period leverage


def test_trend_voltarget_flat_below_trend_ma():
    # Strictly declining price series sits below its own rolling mean throughout
    # (after warmup) -- the trend filter must hold this flat, never long.
    prices = list(np.linspace(200, 100, 60))
    df = make_price_series(prices)
    strat = TrendVolTarget(trend_period=20, target_vol=0.12, vol_window=20, max_leverage=1.5)
    signals = strat.generate_signals(df)
    assert (signals.iloc[25:] == 0).all()


def test_time_series_momentum_long_only_clips_negative_direction():
    # Price lower now than `lookback` days ago (after skip) -> momentum is negative;
    # long-only (allow_short=False) must sit flat, never negative.
    prices = list(np.linspace(150, 100, 80))
    df = make_price_series(prices)
    strat = TimeSeriesMomentum(lookback=50, skip=5, allow_short=False)
    signals = strat.generate_signals(df)
    assert (signals.iloc[55:] >= 0).all()


def test_time_series_momentum_allows_short_when_enabled():
    prices = list(np.linspace(150, 100, 80))
    df = make_price_series(prices)
    strat = TimeSeriesMomentum(lookback=50, skip=5, allow_short=True)
    signals = strat.generate_signals(df)
    assert (signals.iloc[55:] < 0).any()


def test_zscore_meanreversion_entry_and_exit_hysteresis():
    # Range-bound baseline, one sharp one-bar dip (entry), then recovery back
    # to baseline (exit) -- entry should fire on the dip, flatten on recovery,
    # and never re-enter once back near the mean.
    prices = [100.0] * 25 + [70.0] + [100.0] * 10
    df = make_price_series(prices)
    strat = ZScoreMeanReversion(period=20, entry_z=1.5, exit_z=0.25, max_leverage=1.0, regime_period=20, regime_band=0.5)
    signals = strat.generate_signals(df)
    assert signals.iloc[25] == pytest.approx(1.0)  # entered long into the dip
    assert signals.iloc[-1] == 0.0  # flattened once price reverted


def test_zscore_meanreversion_stays_flat_outside_regime_band():
    # A persistent uptrend is never "range-bound" relative to its own long MA
    # by more than regime_band -- with a razor-thin band, the filter should
    # keep this flat throughout despite big z-score swings.
    prices = list(np.linspace(100, 300, 60))
    df = make_price_series(prices)
    strat = ZScoreMeanReversion(period=10, entry_z=0.5, exit_z=0.1, regime_period=20, regime_band=0.001)
    signals = strat.generate_signals(df)
    assert (signals == 0).all()


class ConstantSignal:
    def __init__(self, value, name="const"):
        self.value = value
        self.name = name

    def generate_signals(self, df):
        return pd.Series(self.value, index=df.index)


def test_ensemble_weighted_average():
    df = make_price_series([100.0] * 10)
    ens = Ensemble([ConstantSignal(1.0), ConstantSignal(-0.5)], weights=[0.7, 0.3])
    signals = ens.generate_signals(df)
    assert np.allclose(signals.to_numpy(), 0.7 * 1.0 + 0.3 * -0.5)


def test_ensemble_rejects_mismatched_weights():
    with pytest.raises(ValueError):
        Ensemble([ConstantSignal(1.0), ConstantSignal(-0.5)], weights=[1.0])


def test_juggernaut_constant_leverage_every_bar():
    # No trend filter, no vol targeting, no warmup -- by design, every bar
    # (including the very first) should be exactly `leverage`, regardless of
    # what price does.
    prices = [100.0, 90.0, 150.0, 60.0, 200.0]
    df = make_price_series(prices)
    strat = Juggernaut(leverage=1.5)
    signals = strat.generate_signals(df)
    assert (signals == 1.5).all()


def test_juggernaut_default_leverage_is_above_one():
    df = make_price_series([100.0] * 10)
    strat = Juggernaut()
    signals = strat.generate_signals(df)
    assert (signals > 1.0).all()


def test_colossus_never_drops_below_base_leverage():
    # A straight decline from day one -- the ratchet never unlocks a single
    # step, but the floor must still hold at base_leverage throughout.
    prices = list(np.linspace(100, 50, 60))
    df = make_price_series(prices)
    strat = Colossus(base_leverage=1.5, step_gain=0.10, step=0.2, max_leverage=2.0, smooth_window=5)
    signals = strat.generate_signals(df)
    assert np.allclose(signals.to_numpy(), 1.5)


def test_colossus_ratchets_up_and_never_back_down():
    # Rally past two step thresholds, then give almost all of it back --
    # leverage must rise with the rally and then hold, never fall.
    rally = list(np.linspace(100, 130, 40))   # +30%: unlocks 2 steps at step_gain=0.10
    pullback = list(np.linspace(129, 105, 40))  # gives back most of the rally
    df = make_price_series(rally + pullback)
    strat = Colossus(base_leverage=1.5, step_gain=0.10, step=0.2, max_leverage=2.0, smooth_window=5)
    signals = strat.generate_signals(df)
    assert signals.iloc[-1] > 1.5  # ratchet stayed unlocked
    assert (signals.diff().dropna() >= 0).all()  # never decreases bar-to-bar


def test_colossus_caps_at_max_leverage():
    # A huge rally should unlock far more steps than max_leverage allows for.
    prices = list(np.linspace(100, 400, 80))
    df = make_price_series(prices)
    strat = Colossus(base_leverage=1.5, step_gain=0.10, step=0.2, max_leverage=2.0, smooth_window=5)
    signals = strat.generate_signals(df)
    assert signals.iloc[-1] == pytest.approx(2.0)
