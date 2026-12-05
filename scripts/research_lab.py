"""Research harness: grid-search / prototype new strategies against a
diversified basket, pre-2020 only, and compare to an "average hedge fund"
benchmark (~6-8%/yr, Sharpe ~0.5-0.8 over 2010-2019, per HFRI-adjacent
public estimates -- hedge funds broadly trailed equities that decade but
with much smaller drawdowns).

Not part of the installed package (scratch/dev tool) -- run as:
    venv\\Scripts\\python.exe scripts\\research_lab.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.data import load_ohlcv
from src.engine import BacktestResult, run_backtest
from src.metrics import compute_metrics

TRAIN_START, TRAIN_END = "2010-01-01", "2017-01-01"
TEST_START, TEST_END = "2017-01-01", "2020-01-01"
FULL_START, FULL_END = "2010-01-01", "2020-01-01"

# Diversified basket: equity indices, mega-cap single names across sectors,
# plus bonds + gold so a trend/vol strategy has non-equity assets to rotate
# into -- closer to how a real multi-asset fund is built than an all-SPY book.
UNIVERSE = [
    "SPY", "QQQ", "AAPL", "MSFT", "JNJ", "XOM", "JPM", "WMT", "KO", "PG",
    "TLT", "GLD",
]

CASH_PER_SLEEVE = 10_000


def load_all(start: str, end: str) -> dict[str, pd.DataFrame]:
    return {t: load_ohlcv(t, start, end) for t in UNIVERSE}


def combined_equity(results: list[BacktestResult]) -> pd.Series:
    """Sum of N independent CASH_PER_SLEEVE sub-accounts, one per ticker --
    a simple equal-dollar multi-asset book."""
    curves = [r.equity_curve for r in results]
    df = pd.concat(curves, axis=1)
    df = df.ffill().bfill()
    return df.sum(axis=1)


def portfolio_metrics(results: list[BacktestResult], label: str) -> dict:
    combined = combined_equity(results)
    fake = BacktestResult(
        equity_curve=combined,
        position_curve=pd.Series(dtype=float),
        trades=[],
        realized_pnls=[p for r in results for p in r.realized_pnls],
        initial_cash=CASH_PER_SLEEVE * len(results),
        strategy_name=label,
    )
    return compute_metrics(fake)


def run_portfolio(strategy_factory, data_map: dict[str, pd.DataFrame], label: str, weights: dict[str, float] | None = None) -> dict:
    results = []
    for ticker, df in data_map.items():
        if df.empty or len(df) < 60:
            continue
        strat = strategy_factory()
        cash = CASH_PER_SLEEVE * (weights.get(ticker, 1.0) if weights else 1.0)
        res = run_backtest(df, strat, initial_cash=cash)
        results.append(res)
    return portfolio_metrics(results, label)


def inverse_vol_weights(data_map: dict[str, pd.DataFrame]) -> dict[str, float]:
    """Static risk-parity-style weights: each ticker's allocation is
    proportional to 1/annualized_vol over the given window, normalized so the
    average weight is 1.0 (same total capital as equal-dollar). Computed once
    over whatever window is passed in (callers should pass TRAIN-only data to
    avoid leaking test-period volatility into the weights)."""
    inv_vols = {}
    for t, df in data_map.items():
        vol = df["close"].pct_change().std() * np.sqrt(252)
        inv_vols[t] = 1.0 / vol if vol and vol > 0 else 0.0
    mean_inv_vol = np.mean(list(inv_vols.values()))
    return {t: v / mean_inv_vol for t, v in inv_vols.items()}


def slice_data(data_map: dict[str, pd.DataFrame], start: str, end: str) -> dict[str, pd.DataFrame]:
    out = {}
    for t, df in data_map.items():
        mask = (df.index >= start) & (df.index < end)
        out[t] = df.loc[mask]
    return out


def report(rows: list[dict]) -> None:
    df = pd.DataFrame(rows).set_index("strategy")
    cols = ["cagr_pct", "annualized_vol_pct", "sharpe", "max_drawdown_pct", "total_return_pct", "num_transactions"]
    print(df[cols].to_string())


if __name__ == "__main__":
    from src.strategies import (
        BuyAndHold,
        Ensemble,
        TimeSeriesMomentum,
        TrendVolTarget,
        VolTargetBuyHold,
        ZScoreMeanReversion,
    )

    print("Loading data...")
    full_data = load_all(FULL_START, FULL_END)
    train_data = slice_data(full_data, TRAIN_START, TRAIN_END)
    test_data = slice_data(full_data, TEST_START, TEST_END)

    rp_weights = inverse_vol_weights(train_data)  # derived from TRAIN only, reused for test/full
    print("\nRisk-parity weights (from train-period vol):")
    for t, w in sorted(rp_weights.items(), key=lambda kv: -kv[1]):
        print(f"  {t}: {w:.2f}x")

    candidates = {
        "buy_and_hold": (lambda: BuyAndHold(), None),
        "buy_and_hold_rp": (lambda: BuyAndHold(), rp_weights),
        "voltarget_bh_0.12": (lambda: VolTargetBuyHold(0.12, 20, 1.5), None),
        "voltarget_bh_0.12_rp": (lambda: VolTargetBuyHold(0.12, 20, 1.5), rp_weights),
        "trend_vt_200_0.12": (lambda: TrendVolTarget(200, 0.12, 20, 1.5), None),
        "trend_vt_200_0.12_rp": (lambda: TrendVolTarget(200, 0.12, 20, 1.5), rp_weights),
        "ts_mom_126_10": (lambda: TimeSeriesMomentum(126, 10, 0.12, 20, 1.5, False), None),
        "zscore_mr_regime": (lambda: ZScoreMeanReversion(20, 1.5, 0.25, 1.0, 200, 0.10), None),
        "ens_trend_mom": (lambda: Ensemble([TrendVolTarget(), TimeSeriesMomentum(126, 10)]), None),
        "ens_core70_trend30": (lambda: Ensemble([BuyAndHold(), TrendVolTarget()], [0.7, 0.3]), None),
        "ens_core70_trend30_rp": (lambda: Ensemble([BuyAndHold(), TrendVolTarget()], [0.7, 0.3]), rp_weights),
        "ens_core60_mom40_rp": (lambda: Ensemble([BuyAndHold(), TimeSeriesMomentum(126, 10)], [0.6, 0.4]), rp_weights),
        "ens_3way_core_rp": (lambda: Ensemble([BuyAndHold(), TrendVolTarget(), ZScoreMeanReversion(20, 1.5, 0.25, 1.0, 200, 0.10)], [0.6, 0.3, 0.1]), rp_weights),
        "ens_voltgt_core_trend_rp": (lambda: Ensemble([VolTargetBuyHold(0.12, 20, 1.5), TrendVolTarget(200, 0.12, 20, 1.5)], [0.7, 0.3]), rp_weights),
        "ens_voltgt_core_mom_rp": (lambda: Ensemble([VolTargetBuyHold(0.12, 20, 1.5), TimeSeriesMomentum(126, 10, 0.12, 20, 1.5)], [0.7, 0.3]), rp_weights),
    }

    for label, (start, end) in [("FULL", (FULL_START, FULL_END)), ("TRAIN", (TRAIN_START, TRAIN_END)), ("TEST (OOS)", (TEST_START, TEST_END))]:
        data = slice_data(full_data, start, end)
        print(f"\n=== {label} {start}..{end} ===")
        rows = [run_portfolio(f, data, name, w) for name, (f, w) in candidates.items()]
        report(rows)
