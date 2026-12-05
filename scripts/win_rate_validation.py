"""Reproducible harness for docs/win_rate_research.md: can a strategy beat
plain buy-and-hold's TOTAL RETURN (not Sharpe) on ~9 out of 10 independent
(ticker, time-window) trials?

Two parts:
1. A representative subset of the designs that were tried and rejected on
   TRAIN only (trend filters, vol targeting, drawdown stops, vol-spike
   circuit breakers) -- each one reduces win rate vs. doing nothing.
2. The final validation of `Juggernaut` (constant leverage, never adjusted)
   on data it was never tuned against: held-out tickers, a held-out time
   window, a 12-asset basket spanning the 2008 crash, and a mega-cap sample
   spanning the 2022 bear market.

Not part of the installed package (scratch/dev tool). Run with the
project's venv:
    venv\\Scripts\\python.exe scripts\\win_rate_validation.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from win_rate_lab import (
    UNIVERSE_A_RANGE,
    UNIVERSE_A_TICKERS,
    UNIVERSE_B_RANGE,
    UNIVERSE_B_TICKERS,
    UNIVERSE_C_RANGE,
    UNIVERSE_C_TICKERS,
    load_universe,
    report_win_rate,
    win_rate,
)

from src.strategies import (
    Juggernaut,
    Strategy,
    TimeSeriesMomentum,
    TrendVolTarget,
    VolTargetBuyHold,
)

TRAIN_TICKERS = [t for i, t in enumerate(UNIVERSE_A_TICKERS) if i % 2 == 0]
HOLDOUT_TICKERS = [t for i, t in enumerate(UNIVERSE_A_TICKERS) if i % 2 == 1]
TRAIN_TIME = ("2010-01-01", "2017-01-01")
HOLDOUT_TIME = ("2017-01-01", "2020-12-31")


class CrashGuardLeverage(Strategy):
    """Rejected design: constant leverage, EXCEPT cut to cash once trailing
    drawdown from the running peak close exceeds dd_stop; re-enter on
    recovery. Tested at several dd_stop levels -- all reduced win rate."""

    def __init__(self, lev: float = 2.0, dd_stop: float = 0.20, reentry_band: float = 0.05):
        self.lev, self.dd_stop, self.reentry_band = lev, dd_stop, reentry_band
        self.name = f"crashguard_{lev}_{dd_stop}_{reentry_band}"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"].to_numpy()
        peak = df["close"].cummax().to_numpy()
        dd = close / peak - 1.0
        out = np.zeros(len(df))
        in_position, stop_peak = True, None
        for i in range(len(df)):
            if in_position and dd[i] <= -self.dd_stop:
                in_position, stop_peak = False, peak[i]
            elif not in_position and (close[i] >= stop_peak * (1 - self.reentry_band) or peak[i] > stop_peak):
                in_position = True
            out[i] = self.lev if in_position else 0.0
        return pd.Series(out, index=df.index)


def slice_df(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df.loc[(df.index >= start) & (df.index < end)]


if __name__ == "__main__":
    print(f"Universe A: {len(UNIVERSE_A_TICKERS)} tickers "
          f"({len(TRAIN_TICKERS)} train / {len(HOLDOUT_TICKERS)} holdout)\n")

    full_train_tickers = load_universe(TRAIN_TICKERS, UNIVERSE_A_RANGE)
    train_data = {t: slice_df(df, *TRAIN_TIME) for t, df in full_train_tickers.items()}

    print("=== Part 1: rejected designs, TRAIN only (train tickers x train time) ===")
    rejected = {
        "trend_voltarget(200, 0.25, 20, 2.0)": lambda: TrendVolTarget(200, 0.25, 20, 2.0),
        "ts_momentum(126, 10, vt=0.25, lev=2.0)": lambda: TimeSeriesMomentum(126, 10, 0.25, 20, 2.0, False),
        "voltarget_buyhold(0.40, 20, 2.5)": lambda: VolTargetBuyHold(0.40, 20, 2.5),
        "crashguard(2.0, dd_stop=0.20)": lambda: CrashGuardLeverage(2.0, 0.20, 0.05),
        "crashguard(2.0, dd_stop=0.45)": lambda: CrashGuardLeverage(2.0, 0.45, 0.05),
        "juggernaut(leverage=2.0)  [reference, not rejected]": lambda: Juggernaut(2.0),
    }
    for name, factory in rejected.items():
        report_win_rate(name, win_rate(train_data, factory, [2.0, 4.0, 7.0]))

    print("\n=== Part 2: final validation, Juggernaut(leverage=1.5), never tuned on these ===")
    full_A = load_universe(UNIVERSE_A_TICKERS, UNIVERSE_A_RANGE)
    holdout_tickers_train_time = {t: slice_df(full_A[t], *TRAIN_TIME) for t in HOLDOUT_TICKERS if t in full_A}
    all_tickers_holdout_time = {t: slice_df(df, *HOLDOUT_TIME) for t, df in full_A.items()}
    universe_B = load_universe(UNIVERSE_B_TICKERS, UNIVERSE_B_RANGE)
    universe_C = load_universe(UNIVERSE_C_TICKERS, UNIVERSE_C_RANGE)

    factory = lambda: Juggernaut(1.5)
    report_win_rate("A: holdout TICKERS, train time", win_rate(holdout_tickers_train_time, factory, [2.0, 4.0, 7.0]))
    report_win_rate("A: all tickers, holdout TIME", win_rate(all_tickers_holdout_time, factory, [1.0, 2.0, 3.0]))
    report_win_rate("A: ALL 93 tickers, full range, multi-chunk", win_rate(full_A, factory, [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 11.0]))
    report_win_rate("B: 12-asset basket incl 2008 crash", win_rate(universe_B, factory, [1.0, 2.0, 3.0, 4.0, 6.5, 13.0]))
    report_win_rate("C: mega-caps incl 2022 bear market", win_rate(universe_C, factory, [0.5, 1.0, 1.5, 2.0, 2.5, 5.0]))
