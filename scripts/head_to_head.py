"""Side-by-side comparison: Juggernaut(1.5) vs buy_and_hold.
Win rate, average yearly return (CAGR), and consistency (std dev of
per-trial CAGR) across every independent (ticker, window) trial in all
three validation universes. Reuses win_rate_lab's trial generation.
"""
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
    win_rate,
)

from src.strategies import Juggernaut


def to_cagr(total_return_pct, start, end):
    # total_return_pct <= -100 means the naive (no-margin-call) backtest
    # ended at or below zero equity -- a real account can't go below -100%
    # (you can't lose more than everything), so floor it there instead of
    # raising a negative base to a fractional power (which yields a complex
    # number, not a real loss).
    total_return_pct = max(total_return_pct, -100.0)
    years = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
    if years <= 0:
        return np.nan
    return (((1 + total_return_pct / 100) ** (1 / years)) - 1) * 100

def analyze(label, data_map, chunk_years_list):
    stats = win_rate(data_map, lambda: Juggernaut(1.5), chunk_years_list)
    d = stats["detail"].copy()
    n_wipeouts = int((d["strategy_ret"] <= -100).sum())
    d["strat_cagr"] = [to_cagr(r, s, e) for r, s, e in zip(d["strategy_ret"], d["start"], d["end"])]
    d["bh_cagr"] = [to_cagr(r, s, e) for r, s, e in zip(d["bh_ret"], d["start"], d["end"])]
    d = d.dropna(subset=["strat_cagr", "bh_cagr"])

    n = len(d)
    win_rate_pct = (d["strategy_ret"] > d["bh_ret"]).mean() * 100
    strat_profitable_pct = (d["strategy_ret"] > 0).mean() * 100
    bh_profitable_pct = (d["bh_ret"] > 0).mean() * 100

    print(f"\n=== {label} (n={n} independent ticker/window trials) ===")
    print(f"{'':30s}{'juggernaut_1.5':>18s}{'buy_and_hold':>18s}")
    print(f"{'Win rate vs the other':30s}{win_rate_pct:>17.1f}%{'--':>18s}")
    print(f"{'Avg yearly return (mean CAGR)':30s}{d['strat_cagr'].mean():>17.2f}%{d['bh_cagr'].mean():>17.2f}%")
    print(f"{'Median yearly return':30s}{d['strat_cagr'].median():>17.2f}%{d['bh_cagr'].median():>17.2f}%")
    print(f"{'Consistency (std dev of CAGR)':30s}{d['strat_cagr'].std():>17.2f}%{d['bh_cagr'].std():>17.2f}%")
    print(f"{'Worst-trial CAGR':30s}{d['strat_cagr'].min():>17.2f}%{d['bh_cagr'].min():>17.2f}%")
    print(f"{'Best-trial CAGR':30s}{d['strat_cagr'].max():>17.2f}%{d['bh_cagr'].max():>17.2f}%")
    print(f"{'% of trials individually profitable':30s}{strat_profitable_pct:>17.1f}%{bh_profitable_pct:>17.1f}%")
    if n_wipeouts:
        print(f"  (note: {n_wipeouts}/{n} juggernaut trials hit <= -100% return -- a naive full "
              f"wipeout at this engine's no-margin-call accounting; floored to -100% for CAGR)")
    return d

print("Loading data...")
universe_A = load_universe(UNIVERSE_A_TICKERS, UNIVERSE_A_RANGE)
universe_B = load_universe(UNIVERSE_B_TICKERS, UNIVERSE_B_RANGE)
universe_C = load_universe(UNIVERSE_C_TICKERS, UNIVERSE_C_RANGE)

dA = analyze("Universe A: 93 tickers, 2009-2020 (multi-chunk)", universe_A, [1.0,2.0,3.0,4.0,5.0,7.0,11.0])
dB = analyze("Universe B: 12-asset basket incl. 2008 crash", universe_B, [1.0,2.0,3.0,4.0,6.5,13.0])
dC = analyze("Universe C: mega-caps incl. 2022 bear market", universe_C, [0.5,1.0,1.5,2.0,2.5,5.0])

combined = pd.concat([dA, dB, dC], ignore_index=True)
n = len(combined)
win_rate_pct = (combined["strategy_ret"] > combined["bh_ret"]).mean() * 100
print(f"\n=== POOLED across all {n} trials ===")
print(f"{'':30s}{'juggernaut_1.5':>18s}{'buy_and_hold':>18s}")
print(f"{'Win rate vs the other':30s}{win_rate_pct:>17.1f}%{'--':>18s}")
print(f"{'Avg yearly return (mean CAGR)':30s}{combined['strat_cagr'].mean():>17.2f}%{combined['bh_cagr'].mean():>17.2f}%")
print(f"{'Consistency (std dev of CAGR)':30s}{combined['strat_cagr'].std():>17.2f}%{combined['bh_cagr'].std():>17.2f}%")
print(f"{'% of trials individually profitable':30s}{(combined['strategy_ret']>0).mean()*100:>17.1f}%{(combined['bh_ret']>0).mean()*100:>17.1f}%")
