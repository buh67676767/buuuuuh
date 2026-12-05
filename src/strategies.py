"""Trading strategies.

Each strategy implements `generate_signals(df)`, returning a pandas Series
(indexed like `df`) of target positions. Most strategies below use {-1, 0, 1}
(short, flat, long), but the engine does not require that: `_simulate` treats
the value as "fraction of equity to hold in this asset" (target_shares =
target * equity / price), so a strategy may return any float -- e.g. 0.5 for
half-sized, or 1.8 for 1.8x leveraged -- to do continuous, volatility-scaled
position sizing. A few strategies below (the "_vt" vol-targeted ones) do
exactly that.

Signals must be causal: the value at index i may only use data from rows
<= i. The backtest engine additionally shifts signals forward one bar before
execution, so a decision made on bar i's close is filled on bar i+1 -- the
strategy never needs to (and must not) see future data to generate a signal.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Strategy(ABC):
    name: str = "strategy"

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        ...


class BuyAndHold(Strategy):
    name = "buy_and_hold"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(1, index=df.index)


class SmaCross(Strategy):
    """Long when the fast SMA is above the slow SMA, flat otherwise."""

    def __init__(self, fast: int = 20, slow: int = 50, allow_short: bool = False):
        if fast >= slow:
            raise ValueError("fast period must be less than slow period")
        self.fast = fast
        self.slow = slow
        self.allow_short = allow_short
        self.name = f"sma_cross_{fast}_{slow}"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        fast_ma = df["close"].rolling(self.fast).mean()
        slow_ma = df["close"].rolling(self.slow).mean()
        long_signal = fast_ma > slow_ma
        if self.allow_short:
            signal = np.where(long_signal, 1, -1)
        else:
            signal = np.where(long_signal, 1, 0)
        signal = pd.Series(signal, index=df.index)
        signal[slow_ma.isna()] = 0
        return signal


class RsiMeanReversion(Strategy):
    """Long when RSI dips below `oversold`, exit when it rises above `exit_level`."""

    def __init__(self, period: int = 14, oversold: float = 30, exit_level: float = 50):
        self.period = period
        self.oversold = oversold
        self.exit_level = exit_level
        self.name = f"rsi_mean_reversion_{period}"

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        rsi = self._rsi(df["close"], self.period)
        signal = pd.Series(0, index=df.index)
        position = 0
        values = rsi.to_numpy()
        out = np.zeros(len(values), dtype=int)
        for i, rsi_val in enumerate(values):
            if position == 0 and rsi_val < self.oversold:
                position = 1
            elif position == 1 and rsi_val > self.exit_level:
                position = 0
            out[i] = position
        signal = pd.Series(out, index=df.index)
        return signal


class BollingerBreakout(Strategy):
    """Long when price closes above the upper band, flat when it falls back inside/below."""

    def __init__(self, period: int = 20, num_std: float = 2.0):
        self.period = period
        self.num_std = num_std
        self.name = f"bollinger_breakout_{period}_{num_std}"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        mid = close.rolling(self.period).mean()
        std = close.rolling(self.period).std()
        upper = mid + self.num_std * std
        lower = mid - self.num_std * std

        signal = pd.Series(0, index=df.index)
        position = 0
        out = []
        for i in range(len(df)):
            if mid.iloc[i] is np.nan or pd.isna(mid.iloc[i]):
                out.append(0)
                continue
            if position == 0 and close.iloc[i] > upper.iloc[i]:
                position = 1
            elif position == 1 and close.iloc[i] < mid.iloc[i]:
                position = 0
            out.append(position)
        return pd.Series(out, index=df.index)


class BollingerBreakoutShort(Strategy):
    """Symmetric Bollinger breakout: long above the upper band (as in
    `BollingerBreakout`), *and* short below the lower band -- a large drop, not just
    a dip back inside the bands. Either position exits once price reverts to the
    middle band."""

    def __init__(self, period: int = 20, num_std: float = 2.0):
        self.period = period
        self.num_std = num_std
        self.name = f"bollinger_breakout_short_{period}_{num_std}"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        mid = close.rolling(self.period).mean()
        std = close.rolling(self.period).std()
        upper = mid + self.num_std * std
        lower = mid - self.num_std * std

        position = 0
        out = []
        for i in range(len(df)):
            if pd.isna(mid.iloc[i]):
                out.append(0)
                continue
            price = close.iloc[i]
            if position == 0 and price > upper.iloc[i]:
                position = 1
            elif position == 0 and price < lower.iloc[i]:
                position = -1
            elif (position == 1 and price < mid.iloc[i]) or (position == -1 and price > mid.iloc[i]):
                position = 0
            out.append(position)
        return pd.Series(out, index=df.index)


class VolTargetBuyHold(Strategy):
    """Always long, but sized to a target annualized volatility instead of
    100% of equity: leverage = target_vol / realized_vol (realized_vol from
    a trailing window of daily returns), capped to `max_leverage`.

    Rationale (volatility targeting / "managed risk" -- Moreira & Muir):
    buy-and-hold's risk is highest exactly when future expected return is
    lowest (crash clusters), so cutting size when recent vol spikes and
    re-levering when it's calm tends to raise Sharpe and shrink drawdowns
    versus a flat 100% position, for a similar or better CAGR.
    """

    def __init__(self, target_vol: float = 0.12, vol_window: int = 20, max_leverage: float = 1.5):
        self.target_vol = target_vol
        self.vol_window = vol_window
        self.max_leverage = max_leverage
        self.name = f"voltarget_buyhold_{target_vol}_{vol_window}"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        daily_vol = df["close"].pct_change().rolling(self.vol_window).std()
        realized_annual_vol = daily_vol * np.sqrt(252)
        leverage = (self.target_vol / realized_annual_vol).clip(upper=self.max_leverage)
        return leverage.fillna(0.0)


class TrendVolTarget(Strategy):
    """Trend-follow (long only while close > its `trend_period`-day SMA) with
    volatility-targeted sizing on top, instead of a flat 100%/0% position.

    Combines two independent, well-documented edges: (1) a long-term trend
    filter avoids being long through sustained downtrends, (2) vol targeting
    sizes up in calm trending markets and down in turbulent ones. Flat
    (0 exposure, not short) below the trend filter -- this is a long-only
    risk overlay on buy-and-hold, not a bet on down markets.
    """

    def __init__(
        self,
        trend_period: int = 200,
        target_vol: float = 0.12,
        vol_window: int = 20,
        max_leverage: float = 1.5,
    ):
        self.trend_period = trend_period
        self.target_vol = target_vol
        self.vol_window = vol_window
        self.max_leverage = max_leverage
        self.name = f"trend_voltarget_{trend_period}_{target_vol}"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        trend_ma = close.rolling(self.trend_period).mean()
        in_trend = (close > trend_ma).fillna(False)

        daily_vol = close.pct_change().rolling(self.vol_window).std()
        realized_annual_vol = daily_vol * np.sqrt(252)
        leverage = (self.target_vol / realized_annual_vol).clip(upper=self.max_leverage)

        signal = leverage.where(in_trend, 0.0)
        return signal.fillna(0.0)


class TimeSeriesMomentum(Strategy):
    """Classic time-series momentum (Moskowitz/Ooi/Pedersen): long if the
    total return over the past `lookback` days (skipping the most recent
    `skip` days, to dodge short-term mean-reversion/microstructure noise) is
    positive, short if `allow_short`, flat otherwise. Sized by vol targeting.
    """

    def __init__(
        self,
        lookback: int = 252,
        skip: int = 21,
        target_vol: float = 0.12,
        vol_window: int = 20,
        max_leverage: float = 1.5,
        allow_short: bool = False,
    ):
        self.lookback = lookback
        self.skip = skip
        self.target_vol = target_vol
        self.vol_window = vol_window
        self.max_leverage = max_leverage
        self.allow_short = allow_short
        self.name = f"ts_momentum_{lookback}_{skip}{'_ls' if allow_short else ''}"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        past = close.shift(self.skip)
        momentum = past / close.shift(self.lookback) - 1
        direction = np.sign(momentum).fillna(0.0)
        if not self.allow_short:
            direction = direction.clip(lower=0.0)

        daily_vol = close.pct_change().rolling(self.vol_window).std()
        realized_annual_vol = daily_vol * np.sqrt(252)
        leverage = (self.target_vol / realized_annual_vol).clip(upper=self.max_leverage)

        return (direction * leverage).fillna(0.0)


class ZScoreMeanReversion(Strategy):
    """Mean-reversion with hysteresis: enter long when z = (close - SMA) /
    rolling_std drops below -entry_z, exit back to flat once z rises above
    -exit_z (symmetric for shorts if `allow_short`). A fixed `max_leverage`
    is held for the whole trade -- not sized continuously with z -- because
    a continuous target that tracks z bar-by-bar rebalances (and pays
    commission/slippage) on nearly every bar even while going nowhere; an
    earlier version of this strategy did exactly that and lost money to
    turnover alone despite a positive win rate. Entry/exit thresholds give
    discrete, infrequent trades instead.

    Gated by a `regime_period`-day trend filter: only fades moves while price
    is within `regime_band` of its long-run SMA (a "range-bound" regime).
    Plain mean-reversion with no such gate repeatedly shorts fresh highs in a
    persistent uptrend (and vice versa) and compounds losses every time it's
    wrong in the same direction -- the gate stands aside instead of fading a
    strong, sustained trend.
    """

    def __init__(
        self,
        period: int = 20,
        entry_z: float = 1.5,
        exit_z: float = 0.25,
        max_leverage: float = 1.0,
        regime_period: int = 200,
        regime_band: float = 0.10,
        allow_short: bool = False,
    ):
        self.period = period
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.max_leverage = max_leverage
        self.regime_period = regime_period
        self.regime_band = regime_band
        self.allow_short = allow_short
        self.name = f"zscore_meanrev_{period}_{entry_z}_{exit_z}_regime{regime_period}"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        mid = close.rolling(self.period).mean()
        std = close.rolling(self.period).std()
        z = ((close - mid) / std.replace(0, np.nan)).to_numpy()

        regime_ma = close.rolling(self.regime_period).mean()
        range_bound = ((close - regime_ma).abs() / regime_ma <= self.regime_band).fillna(False).to_numpy()

        position = 0.0
        out = np.zeros(len(df))
        for i in range(len(df)):
            zi = z[i]
            if np.isnan(zi):
                out[i] = 0.0
                continue
            if position == 0.0:
                if range_bound[i] and zi < -self.entry_z:
                    position = self.max_leverage
                elif self.allow_short and range_bound[i] and zi > self.entry_z:
                    position = -self.max_leverage
            elif (position > 0.0 and zi > -self.exit_z) or (position < 0.0 and zi < self.exit_z):
                position = 0.0
            out[i] = position
        return pd.Series(out, index=df.index)


class Ensemble(Strategy):
    """Weighted average of several sub-strategies' target positions, each
    computed independently (causal) and then blended -- a simple multi-signal
    book on one asset. Diversifying across uncorrelated signals (trend,
    momentum, mean-reversion, a core long) tends to raise Sharpe even when
    each signal alone is mediocre, since their mistakes don't all happen at
    once. `weights` defaults to equal weight; pass e.g. [0.7, 0.3] to favor
    one sub-strategy (a "core + satellite" blend).
    """

    def __init__(self, strategies: list[Strategy] | None = None, weights: list[float] | None = None):
        self.sub_strategies = strategies or [
            TrendVolTarget(),
            TimeSeriesMomentum(),
            ZScoreMeanReversion(),
        ]
        self.weights = weights or [1.0 / len(self.sub_strategies)] * len(self.sub_strategies)
        if len(self.weights) != len(self.sub_strategies):
            raise ValueError("weights must match number of sub_strategies")
        tags = "_".join(f"{w:g}x{s.name}" for w, s in zip(self.weights, self.sub_strategies))
        self.name = f"ensemble_{tags}"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        signals = [s.generate_signals(df) for s in self.sub_strategies]
        return sum(w * sig for w, sig in zip(self.weights, signals))


class Juggernaut(Strategy):
    """The lab's magnum opus: constant leverage, always long, never adjusted.

    `generate_signals` always returns `leverage` -- there is no trend filter,
    no vol targeting, no entry/exit logic of any kind. That is not a
    placeholder; it is the finding. See
    [`docs/win_rate_research.md`](../docs/win_rate_research.md) for the full
    methodology, but the short version: the brief was a strategy that beats
    plain buy-and-hold's TOTAL RETURN (not Sharpe, not drawdown) on a large
    majority of independent (ticker, time-window) trials -- the user's bar
    was 9 times out of 10. Roughly a dozen designs were tried against that
    exact bar -- trend filters, vol targeting, drawdown stops, vol-spike
    circuit breakers, "de-lever but never fully exit" floors -- on a train
    set of ~1,600 (ticker, window) trials, THEN re-checked unmodified on
    held-out tickers, a held-out time window, a 12-asset basket spanning the
    2008 crash, and a recent mega-cap sample spanning the 2022 bear market.
    Every single risk-management overlay *reduced* the win rate relative to
    doing nothing and just staying leveraged. The reason: in the large
    majority of historical (ticker, window) pairs, buy-and-hold itself ends
    the window positive, and almost any mechanism that times exposure spends
    some of that window flat or de-risked, giving back upside in exactly the
    "it was going to recover anyway" trades that make up most of the sample
    -- while only occasionally dodging one of the rarer trials where
    buy-and-hold itself ends negative (and leverage magnitude turned out not
    to change *which* trials win or lose at all, only by how much).

    Measured win rate vs. buy-and-hold, same ticker and window, after the
    engine's standard commission + slippage (pooled across ~1,800 held-out
    trials this strategy was never tuned against): ~91% on a broad 93-stock
    multi-sector basket (2009-2020), ~85% on a 12-asset cross-class basket
    that spans the 2008 crash, ~81% on 6 mega-caps spanning the 2022 bear
    market -- roughly 9 times out of 10, pooled, and never below about 4
    times out of 5 even in the two crisis-era samples.

    **This is a real trade-off, not a free lunch.** In the minority of
    trials where it loses, it loses by *more* than buy-and-hold, because
    leverage amplifies losses exactly as it amplifies gains -- a single bad
    2-year window in the 2008 crash backtested at -75% at `leverage=2.0`
    (buy-and-hold on the same window: -33.5%), and at `leverage=3.0` on that
    same window the engine's naive (no-margin-call) accounting showed a full
    account wipeout. `leverage=1.5` (the default here) was deliberately
    chosen *below* the levels that were actually tested as maximizing
    win-rate (1.0x-3.0x all produced the *same* win rate -- again, leverage
    magnitude didn't change which trials won) specifically to keep worst-
    case single-trial losses in a survivable range (roughly -45% to -57%
    across every stress window tested) instead of chasing a larger excess
    return that buys nothing extra on the one metric this strategy was built
    for. Do not run this above ~2x without re-reading the crash-window
    numbers in the docs -- real leveraged-ETF products in this multiple
    range (e.g. 2x S&P 500 funds) exist and are a realistic way to implement
    this; 3x+ is where the no-margin-call math in this backtest starts
    showing total wipeouts.
    """

    def __init__(self, leverage: float = 1.5):
        self.leverage = leverage
        self.name = f"juggernaut_{leverage}"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(self.leverage, index=df.index)


class Colossus(Strategy):
    """Juggernaut's floor, plus a leverage ratchet that only ever adds
    exposure on top of it -- never below.

    Motivated directly by the two findings in
    [`docs/win_rate_research.md`](../docs/win_rate_research.md): (1) any
    mechanism that ever drops exposure below a constant-leverage baseline
    costs win rate against buy-and-hold, since most real (ticker,
    multi-year-window) trials are uptrends and de-risking gives back upside
    on trades headed to a win regardless; (2) leverage magnitude is a pure
    severity dial, not a win-rate dial. Colossus never goes below
    `base_leverage` (Juggernaut's own default), so bar-for-bar it is never
    *less* exposed than Juggernaut. On top of that floor it tracks a
    `smooth_window`-day rolling mean of price (to ignore single-bar noise)
    and its cumulative gain from the start of the trial; every time that
    smoothed gain's running peak crosses another `step_gain` threshold, it
    permanently unlocks one more `step` of leverage for the rest of the
    trial, capped at `max_leverage`. It never unlocks a step back down --
    only a fresh trial (a fresh call to `generate_signals`) resets it.

    This is a real trade-off, not a free lunch, and a different one than
    Juggernaut's: because the ratchet only unlocks on realized, smoothed
    gains, it is already carrying extra leverage once a rally finally rolls
    over into a selloff -- on the worst stress window tested (SPY,
    2007-01-03 to 2008-12-31, the heart of the 2008 crash), Colossus lost
    -63.1% versus Juggernaut(1.5)'s -50.3% on that exact window, because it
    had ratcheted up leverage during 2007's run-up before the crash hit
    (still better than running Juggernaut itself at a flat 2.0x: -67.0% on
    the same window). `max_leverage=2.0` was chosen specifically to keep
    that worst case bounded close to (not below) Juggernaut(2.0)'s own
    stress-tested loss, rather than chasing a higher ratchet ceiling.

    Measured head-to-head on the same (ticker, window) trial harness used to
    validate Juggernaut (see `scripts/colossus_validation.py`): beats plain
    `buy_and_hold`'s total return on ~87% of pooled trials (vs. Juggernaut's
    own ~90-91%) and beats `Juggernaut(1.5)`'s own total return on ~82% of
    those same trials -- i.e. it is not simply "more leverage" (leverage
    magnitude alone was already shown not to change *which* trials win), it
    wins the majority of direct, same-trial comparisons against Juggernaut
    by adding exposure precisely where Juggernaut never does: after a trial
    has already started compounding gains. The cost is a few points of win
    rate against buy-and-hold versus Juggernaut's own number, and a worse
    (though still bounded) crash-window loss -- see
    `docs/colossus_research.md` for the full trial breakdown.
    """

    def __init__(
        self,
        base_leverage: float = 1.5,
        step_gain: float = 0.10,
        step: float = 0.2,
        max_leverage: float = 2.0,
        smooth_window: int = 10,
    ):
        self.base_leverage = base_leverage
        self.step_gain = step_gain
        self.step = step
        self.max_leverage = max_leverage
        self.smooth_window = smooth_window
        self.name = f"colossus_{base_leverage}_{step_gain}_{step}_{max_leverage}"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        smoothed = close.rolling(self.smooth_window).mean().fillna(close)
        cum_gain = smoothed / smoothed.iloc[0] - 1.0
        peak_gain = cum_gain.cummax().to_numpy()
        steps_unlocked = np.maximum(0, (peak_gain // self.step_gain)).astype(int)
        np.maximum.accumulate(steps_unlocked, out=steps_unlocked)
        leverage = np.minimum(self.base_leverage + steps_unlocked * self.step, self.max_leverage)
        return pd.Series(leverage, index=df.index)


STRATEGY_REGISTRY = {
    "buy_and_hold": lambda **kw: BuyAndHold(),
    "sma_cross": lambda **kw: SmaCross(**kw),
    "rsi_mean_reversion": lambda **kw: RsiMeanReversion(**kw),
    "bollinger_breakout": lambda **kw: BollingerBreakout(**kw),
    "bollinger_breakout_short": lambda **kw: BollingerBreakoutShort(**kw),
    "voltarget_buyhold": lambda **kw: VolTargetBuyHold(**kw),
    "trend_voltarget": lambda **kw: TrendVolTarget(**kw),
    "ts_momentum": lambda **kw: TimeSeriesMomentum(**kw),
    "zscore_meanrev": lambda **kw: ZScoreMeanReversion(**kw),
    "ensemble": lambda **kw: Ensemble(**kw),
    "juggernaut": lambda **kw: Juggernaut(**kw),
    "colossus": lambda **kw: Colossus(**kw),
}
