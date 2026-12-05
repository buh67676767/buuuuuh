"""Research harness for one specific question: can a strategy beat plain
buy-and-hold's TOTAL RETURN (not just Sharpe) on a large majority of
independent (ticker, time-window) trials -- the user's target is 9/10.

This is a different, harder objective than docs/vol_target_research.md
(which optimized Sharpe/drawdown and explicitly accepted lower CAGR than
buy-and-hold). Beating raw total return most of the time requires an edge
in BOTH directions: capture upside as well as buy-and-hold during trends
(ideally with leverage, to compound faster), while dodging enough of the
drawdowns in choppy/declining windows to flip those trials from a loss
into a win.

Not part of the installed package (scratch/dev tool). Run with the
project's venv:
    venv\\Scripts\\python.exe scripts\\win_rate_lab.py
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

from src.engine import run_backtest
from src.metrics import compute_metrics
from src.strategies import BuyAndHold

RAW_DIR = ROOT / "data" / "raw"

# ---------------------------------------------------------------------------
# Data loading directly from the existing CSV cache (offline -- no network).
# ---------------------------------------------------------------------------

UNIVERSE_A_TICKERS = sorted(
    p.name.split("_1d_2009-10-22_2020-12-31.csv")[0]
    for p in RAW_DIR.glob("*_1d_2009-10-22_2020-12-31.csv")
)
UNIVERSE_A_RANGE = ("2009-10-22", "2020-12-31")

UNIVERSE_B_TICKERS = ["SPY", "QQQ", "AAPL", "MSFT", "JNJ", "XOM", "JPM", "WMT", "KO", "PG", "TLT", "GLD"]
UNIVERSE_B_RANGE = ("2007-01-01", "2020-01-01")

UNIVERSE_C_TICKERS = ["AAPL", "AMZN", "GOOGL", "MSFT", "NVDA", "TSLA"]
UNIVERSE_C_RANGE = ("2021-08-23", "2026-11-02")


def load_csv(ticker: str, start: str, end: str) -> pd.DataFrame:
    path = RAW_DIR / f"{ticker}_1d_{start}_{end}.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df


def load_universe(tickers: list[str], date_range: tuple[str, str]) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tickers:
        try:
            out[t] = load_csv(t, *date_range)
        except FileNotFoundError:
            continue
    return out


# ---------------------------------------------------------------------------
# Window generation: split each ticker's history into several independent,
# non-overlapping trial windows so one mega bull run doesn't just become one
# single data point.
# ---------------------------------------------------------------------------

def make_windows(df: pd.DataFrame, chunk_years: float, min_bars: int = 300) -> list[pd.DataFrame]:
    """Non-overlapping chunks of ~chunk_years each, dropped if too short."""
    if df.empty:
        return []
    chunk_days = int(chunk_years * 365.25)
    start = df.index[0]
    end = df.index[-1]
    windows = []
    cursor = start
    while cursor < end:
        nxt = cursor + pd.Timedelta(days=chunk_days)
        sub = df.loc[(df.index >= cursor) & (df.index < nxt)]
        if len(sub) >= min_bars:
            windows.append(sub)
        cursor = nxt
    return windows


# ---------------------------------------------------------------------------
# Core trial runner
# ---------------------------------------------------------------------------

def run_trial(df: pd.DataFrame, strategy_factory) -> tuple[float, float] | None:
    """One (ticker, window) trial: returns (strategy_total_return, bh_total_return)."""
    if len(df) < 60:
        return None
    strat_result = run_backtest(df, strategy_factory())
    bh_result = run_backtest(df, BuyAndHold())
    s_ret = compute_metrics(strat_result)["total_return_pct"]
    b_ret = compute_metrics(bh_result)["total_return_pct"]
    if np.isnan(s_ret) or np.isnan(b_ret):
        return None
    return s_ret, b_ret


def win_rate(
    data_map: dict[str, pd.DataFrame],
    strategy_factory,
    chunk_years_list: list[float],
    min_bars: int = 300,
) -> dict:
    """Evaluate strategy vs buy-and-hold across every (ticker, chunk_years, window)
    trial generated from data_map. Returns summary stats."""
    trials = []
    for ticker, df in data_map.items():
        for cy in chunk_years_list:
            for w in make_windows(df, cy, min_bars):
                r = run_trial(w, strategy_factory)
                if r is not None:
                    trials.append((ticker, cy, w.index[0].date(), w.index[-1].date(), *r))

    if not trials:
        return {"n": 0, "win_rate_pct": np.nan, "mean_excess_pct": np.nan}

    trial_df = pd.DataFrame(
        trials, columns=["ticker", "chunk_years", "start", "end", "strategy_ret", "bh_ret"]
    )
    trial_df["win"] = trial_df["strategy_ret"] > trial_df["bh_ret"]
    trial_df["excess"] = trial_df["strategy_ret"] - trial_df["bh_ret"]

    return {
        "n": len(trial_df),
        "win_rate_pct": round(trial_df["win"].mean() * 100, 2),
        "mean_excess_pct": round(trial_df["excess"].mean(), 2),
        "median_excess_pct": round(trial_df["excess"].median(), 2),
        "mean_strategy_ret_pct": round(trial_df["strategy_ret"].mean(), 2),
        "mean_bh_ret_pct": round(trial_df["bh_ret"].mean(), 2),
        "detail": trial_df,
    }


def report_win_rate(label: str, stats: dict) -> None:
    print(
        f"{label:40s} n={stats['n']:4d}  win_rate={stats['win_rate_pct']:6.2f}%  "
        f"mean_excess={stats['mean_excess_pct']:+7.2f}pp  "
        f"(strat {stats['mean_strategy_ret_pct']:+8.2f}% vs b&h {stats['mean_bh_ret_pct']:+8.2f}%)"
    )
