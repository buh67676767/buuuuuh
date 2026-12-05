"""Three-way comparison: buy_and_hold vs. Juggernaut(1.5) vs. Colossus
(default params), across every independent (ticker, window) trial in all
three validation universes. For each trial, reports which strategy had the
single highest total return ("win the trial" -- a 3-way horse race, not a
pairwise comparison), plus average/median/consistency of yearly return
(CAGR) and other stats per strategy. Reuses win_rate_lab's trial generation
and head_to_head.py's CAGR-from-total-return conversion.

Not part of the installed package (scratch/dev tool). Run with the
project's venv:
    venv\\Scripts\\python.exe scripts\\three_way_comparison.py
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

STRATS = {
    "buy_and_hold": lambda: BuyAndHold(),
    "juggernaut_1.5": lambda: Juggernaut(1.5),
    "colossus": lambda: Colossus(),
}


def to_cagr(total_return_pct: float, start, end) -> float:
    # -100% floor: a real account can't lose more than everything, and the
    # engine's naive (no-margin-call) accounting can show total_return below
    # -100 for a leveraged strategy -- raising a negative base to a
    # fractional power there yields a complex number, not a real loss.
    total_return_pct = max(total_return_pct, -100.0)
    years = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
    if years <= 0:
        return np.nan
    return (((1 + total_return_pct / 100) ** (1 / years)) - 1) * 100


def run_trial(df: pd.DataFrame) -> tuple | None:
    if len(df) < 60:
        return None
    rets = {}
    for name, factory in STRATS.items():
        rets[name] = compute_metrics(run_backtest(df, factory()))["total_return_pct"]
    if any(np.isnan(v) for v in rets.values()):
        return None
    return tuple(rets[name] for name in STRATS)


def collect_trials(data_map, chunk_years_list, min_bars: int = 300) -> pd.DataFrame:
    rows = []
    for ticker, df in data_map.items():
        for cy in chunk_years_list:
            for w in make_windows(df, cy, min_bars):
                r = run_trial(w)
                if r is not None:
                    rows.append((ticker, cy, w.index[0].date(), w.index[-1].date(), *r))
    cols = ["ticker", "chunk_years", "start", "end"] + list(STRATS)
    return pd.DataFrame(rows, columns=cols)


def add_cagr_and_winner(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for name in STRATS:
        d[f"{name}_cagr"] = [to_cagr(r, s, e) for r, s, e in zip(d[name], d["start"], d["end"])]
    d["winner"] = d[list(STRATS)].idxmax(axis=1)
    return d.dropna(subset=[f"{n}_cagr" for n in STRATS])


def report(label: str, d: pd.DataFrame) -> None:
    n = len(d)
    print(f"\n=== {label} (n={n} independent ticker/window trials) ===")
    header = f"{'':32s}" + "".join(f"{name:>16s}" for name in STRATS)
    print(header)

    win_pcts = (d["winner"].value_counts(normalize=True) * 100).reindex(STRATS).fillna(0.0)
    print(f"{'% of trials this one wins outright':32s}" + "".join(f"{win_pcts[n_]:>15.1f}%" for n_ in STRATS))

    print(f"{'Avg yearly return (mean CAGR)':32s}" + "".join(f"{d[f'{n_}_cagr'].mean():>15.2f}%" for n_ in STRATS))
    print(f"{'Median yearly return':32s}" + "".join(f"{d[f'{n_}_cagr'].median():>15.2f}%" for n_ in STRATS))
    print(f"{'Consistency (std dev of CAGR)':32s}" + "".join(f"{d[f'{n_}_cagr'].std():>15.2f}%" for n_ in STRATS))
    print(f"{'Worst-trial CAGR':32s}" + "".join(f"{d[f'{n_}_cagr'].min():>15.2f}%" for n_ in STRATS))
    print(f"{'Best-trial CAGR':32s}" + "".join(f"{d[f'{n_}_cagr'].max():>15.2f}%" for n_ in STRATS))
    print(f"{'% of trials individually profitable':32s}" + "".join(f"{(d[n_] > 0).mean()*100:>15.1f}%" for n_ in STRATS))

    for n_ in STRATS:
        n_wipe = int((d[n_] <= -100).sum())
        if n_wipe:
            print(f"  (note: {n_wipe}/{n} {n_} trials hit <= -100% return -- floored to -100% for CAGR)")


if __name__ == "__main__":
    print("Loading data...")
    universe_A = load_universe(UNIVERSE_A_TICKERS, UNIVERSE_A_RANGE)
    universe_B = load_universe(UNIVERSE_B_TICKERS, UNIVERSE_B_RANGE)
    universe_C = load_universe(UNIVERSE_C_TICKERS, UNIVERSE_C_RANGE)

    dA = add_cagr_and_winner(collect_trials(universe_A, [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 11.0]))
    dB = add_cagr_and_winner(collect_trials(universe_B, [1.0, 2.0, 3.0, 4.0, 6.5, 13.0]))
    dC = add_cagr_and_winner(collect_trials(universe_C, [0.5, 1.0, 1.5, 2.0, 2.5, 5.0]))

    report("Universe A: 93 tickers, 2009-2020 (multi-chunk)", dA)
    report("Universe B: 12-asset basket incl. 2008 crash", dB)
    report("Universe C: mega-caps incl. 2022 bear market", dC)

    pooled = pd.concat([dA, dB, dC], ignore_index=True)
    report("POOLED across all trials", pooled)
