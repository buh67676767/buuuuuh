"""Reproducible harness for docs/colossus_research.md: does `Colossus` beat
BOTH plain buy-and-hold's total return AND `Juggernaut(1.5)`'s own total
return on a majority of independent (ticker, time-window) trials?

Reuses win_rate_lab's trial/window generation and the same TRAIN/HOLDOUT
split used in scripts/win_rate_validation.py, so the design (chosen by
scratch experiments against TRAIN only) is reported here only against data
it was never tuned on: holdout tickers, a held-out time window, a 12-asset
basket spanning the 2008 crash, and a mega-cap sample spanning the 2022 bear
market.

Not part of the installed package (scratch/dev tool). Run with the
project's venv:
    venv\\Scripts\\python.exe scripts\\colossus_validation.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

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
    make_windows,
)

from src.engine import run_backtest
from src.metrics import compute_metrics
from src.strategies import BuyAndHold, Colossus, Juggernaut

HOLDOUT_TICKERS = [t for i, t in enumerate(UNIVERSE_A_TICKERS) if i % 2 == 1]
HOLDOUT_TIME = ("2017-01-01", "2020-12-31")


def slice_df(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df.loc[(df.index >= start) & (df.index < end)]


def run_trial_3way(df: pd.DataFrame, strategy_factory) -> tuple[float, float, float] | None:
    """One (ticker, window) trial: (colossus_ret, juggernaut_ret, bh_ret)."""
    if len(df) < 60:
        return None
    s = compute_metrics(run_backtest(df, strategy_factory()))["total_return_pct"]
    j = compute_metrics(run_backtest(df, Juggernaut(1.5)))["total_return_pct"]
    b = compute_metrics(run_backtest(df, BuyAndHold()))["total_return_pct"]
    if any(np.isnan(x) for x in (s, j, b)):
        return None
    return s, j, b


def three_way_win_rate(data_map, strategy_factory, chunk_years_list, min_bars: int = 300) -> pd.DataFrame | None:
    rows = []
    for ticker, df in data_map.items():
        for cy in chunk_years_list:
            for w in make_windows(df, cy, min_bars):
                r = run_trial_3way(w, strategy_factory)
                if r is not None:
                    rows.append((ticker, cy, w.index[0].date(), w.index[-1].date(), *r))
    if not rows:
        return None
    d = pd.DataFrame(rows, columns=["ticker", "chunk_years", "start", "end", "colossus_ret", "jugg_ret", "bh_ret"])
    d["win_vs_bh"] = d["colossus_ret"] > d["bh_ret"]
    d["win_vs_jugg"] = d["colossus_ret"] > d["jugg_ret"]
    return d


def report(label: str, d: pd.DataFrame) -> None:
    n = len(d)
    print(
        f"{label:40s} n={n:5d}  vs_buyhold={d['win_vs_bh'].mean() * 100:6.2f}%  "
        f"vs_juggernaut={d['win_vs_jugg'].mean() * 100:6.2f}%  "
        f"mean_excess_vs_jugg={(d['colossus_ret'] - d['jugg_ret']).mean():+7.2f}pp"
    )


if __name__ == "__main__":
    factory = lambda: Colossus(base_leverage=1.5, step_gain=0.10, step=0.2, max_leverage=2.0, smooth_window=10)

    print("=== Validation (never tuned against this data) ===\n")
    full_A = load_universe(UNIVERSE_A_TICKERS, UNIVERSE_A_RANGE)
    holdout_tickers_train_time = {t: slice_df(full_A[t], "2010-01-01", "2017-01-01") for t in HOLDOUT_TICKERS if t in full_A}
    all_tickers_holdout_time = {t: slice_df(df, *HOLDOUT_TIME) for t, df in full_A.items()}
    universe_B = load_universe(UNIVERSE_B_TICKERS, UNIVERSE_B_RANGE)
    universe_C = load_universe(UNIVERSE_C_TICKERS, UNIVERSE_C_RANGE)

    dA1 = three_way_win_rate(holdout_tickers_train_time, factory, [2.0, 4.0, 7.0])
    dA2 = three_way_win_rate(all_tickers_holdout_time, factory, [1.0, 2.0, 3.0])
    dA3 = three_way_win_rate(full_A, factory, [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 11.0])
    dB = three_way_win_rate(universe_B, factory, [1.0, 2.0, 3.0, 4.0, 6.5, 13.0])
    dC = three_way_win_rate(universe_C, factory, [0.5, 1.0, 1.5, 2.0, 2.5, 5.0])

    report("A: holdout tickers, train time", dA1)
    report("A: all tickers, holdout time", dA2)
    report("A: all 93 tickers, full range, multi-chunk", dA3)
    report("B: 12-asset basket incl 2008 crash", dB)
    report("C: mega-caps incl 2022 bear market", dC)

    pooled = pd.concat([dA1, dA2, dA3, dB, dC], ignore_index=True)
    print()
    report("POOLED across all trials", pooled)
