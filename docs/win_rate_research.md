# Juggernaut: beating buy-and-hold's total return 9 times out of 10

Research pass with a different, harder objective than
[`docs/vol_target_research.md`](vol_target_research.md) (which optimized
Sharpe and drawdown and explicitly accepted *lower* CAGR than buy-and-hold).
The brief here: find a strategy that beats plain buy-and-hold's **total
return** -- not Sharpe, not drawdown, not win rate per trade -- on a large
majority of independent (ticker, time-window) trials. Target: 9 times out
of 10. Scratch harness: [`scripts/win_rate_lab.py`](../scripts/win_rate_lab.py)
(trial/metric definitions) and
[`scripts/win_rate_validation.py`](../scripts/win_rate_validation.py)
(reproduces every number below).

## The metric

A "trial" is one (ticker, time-window) pair. For each trial: run the
strategy and plain `buy_and_hold` through the same `engine.run_backtest`
(same commission/slippage) over the identical slice of data, and compare
**total return**. A "win" is `strategy_total_return > buyhold_total_return`
on that exact slice -- strictly greater, so a tie (e.g. comparing
buy-and-hold to itself) is not a win. Win rate = wins / trials.

To get enough independent trials to make a "9 out of 10" claim meaningful
(rather than one lucky backtest), each ticker's history is cut into several
non-overlapping windows of multiple lengths (1-13 years depending on the
dataset) and every (ticker, window) combination with enough bars becomes
one trial.

## Data (offline, all from the existing `data/raw/` cache)

- **Universe A**: 93 large-cap tech/growth names (the lab's existing
  Pattern-Match bank universe), 2009-10-22 to 2020-12-31. Split 50/50 by
  ticker into TRAIN (47) / HOLDOUT (46); TRAIN also time-sliced to
  2010-01-01..2017-01-01 for parameter selection, with 2017-01-01..2020-12-31
  held out as a time-based test.
- **Universe B**: `SPY, QQQ, AAPL, MSFT, JNJ, XOM, JPM, WMT, KO, PG, TLT,
  GLD`, 2007-01-01 to 2020-01-01 -- the same diversified basket as the
  vol-target research, chosen here specifically because it spans the full
  2008 financial crisis. Used only for final validation, never for tuning.
- **Universe C**: `AAPL, AMZN, GOOGL, MSFT, NVDA, TSLA`, 2021-08-23 to
  2026-11-02 -- the most recent data in the cache, spanning the 2022
  rate-hike bear market through the current AI-led bull run. Used only for
  final validation.

**Caveats carried over from the vol-target research**: these are
survivorship-biased, hand-picked (or pattern-bank-selected) baskets of
names that mostly did well over the long run; a point-in-time, broad
universe would be needed for a rigorous absolute alpha claim. Treat this as
"does a leveraged-buy-and-hold edge show up on a large, varied sample of
real tickers and real crises", not "this specific basket is investable
advice".

## What was tried and rejected (TRAIN only)

All of the following were designed and parameter-searched on TRAIN (47
tickers x 2010-2017) only, before ever touching Universe B, C, or the
holdout slices of A:

| Design | TRAIN win rate |
|---|---|
| `trend_voltarget(200, target_vol=0.25, lev=2.0)` -- trend filter + vol-targeted sizing | 11-14% |
| `ts_momentum(126, 10, vt=0.25, lev=2.0)` -- 6-month momentum, vol-targeted | 8-12% |
| `voltarget_buyhold(0.30-0.60, lev=2.0-3.0)` -- vol targeting, no trend filter, always invested | 48-52% |
| trend-gated leverage, floor at 0x on trend break | 44-58% |
| trend-gated leverage, floor at 1x (de-risk, never fully exit) on trend break | 72% |
| drawdown circuit breaker (exit at -10% to -45% from peak, re-enter on recovery) | 21-79%, rising toward (but never reaching) the no-overlay baseline as the stop is loosened |
| realized-vol circuit breaker (delever on vol spike, re-enter once vol subsides) | 59-78% |
| **constant leverage, never adjusted, always invested (`Juggernaut`)** | **90%** |

The pattern was completely consistent across every variant: **any
mechanism that ever reduces exposure below its baseline level costs more
win rate than it buys.** The loosest version of every circuit breaker
(biggest stop, fewest triggers) always scored closest to the no-overlay
baseline, and no variant ever matched, let alone beat, doing nothing.

### Why

In the large majority of real (ticker, multi-year-window) pairs, the stock
itself ends the window higher than it started -- equities drift up more
often than not. Any strategy that times exposure (trend filter, vol target,
stop-loss) spends part of *those* windows flat or de-risked on the way to
a drawdown that, within the window, recovers -- giving back upside in
trades that were headed to a win regardless. That cost is paid on nearly
every trial. The payoff -- dodging a trial where buy-and-hold itself ends
negative -- only arrives in the minority of trials where the window really
is a net loser, which is comparatively rare in this kind of sample. Net:
the described cost is paid far more often than the benefit is collected.

A second, independent finding: **leverage magnitude does not change which
trials win or lose**, only by how much. `Juggernaut(1.0)`,
`Juggernaut(1.5)`, `Juggernaut(2.0)`, and `Juggernaut(3.0)` produced
*identical* win rates against buy-and-hold in every universe tested
(`leverage=1.0` is of course buy-and-hold vs. itself, 0% by the strict
tie-is-not-a-win rule) -- the sign of (strategy return - buyhold return)
doesn't flip with leverage, only its size does. That made leverage a pure
severity dial, not a win-rate dial, which is what motivated picking a
conservative default (see below) instead of maximizing excess return.

## Final result: `Juggernaut`

`src/strategies.py::Juggernaut` -- constant leverage, always long, no
trend filter, no vol targeting, no entry/exit logic. `generate_signals`
always returns `leverage` (default 1.5). Registered as `"juggernaut"` in
`STRATEGY_REGISTRY`.

Validated -- unmodified, no further tuning -- on data never used to pick
`leverage` or any other parameter:

| Validation set | Trials (n) | Win rate | Mean excess return |
|---|---|---|---|
| Universe A: holdout tickers, train-era time window | 243 | **91.36%** | +60.70pp |
| Universe A: all 93 tickers, holdout time window (2017-2020) | 267 | **92.51%** | +62.08pp |
| Universe A: all 93 tickers, full 2009-2020 range, multi-chunk | 1,580 | **91.46%** | +101.79pp |
| Universe B: 12-asset basket spanning the 2008 crash | 192 | **85.42%** | +34.94pp |
| Universe C: mega-caps spanning the 2022 bear market | 54 | **81.48%** | +34.97pp |

Pooled across all 2,336 trials: **~90.0%** win rate -- almost exactly the
9-out-of-10 target. The two crisis-spanning validation sets (B, C) sit
below that pooled number (85% and 81%), which is the honest way to read
this: in a sample dominated by genuine bear-market and crash windows, the
hit rate drops to roughly 4-5 wins out of 6, not 9 out of 10. In a broader,
more typical sample of (ticker, multi-year window) pairs it clears 9/10.

## The trade-off (read this before using `leverage` > 1.5)

This is not a free lunch. In every losing trial, `Juggernaut` loses by
*more* than buy-and-hold, because leverage amplifies losses exactly as it
amplifies gains. Worst single-trial result found in testing, `SPY`
2007-01-03 to 2008-12-31 (the heart of the 2008 crash, buy-and-hold itself
down -33.5% over that window):

| Leverage | Strategy total return | Outcome |
|---|---|---|
| 1.25x | -47.1% | severe but survivable |
| 1.5x (default) | -56.6% | severe but survivable |
| 2.0x | -75.4% | severe but survivable |
| 3.0x | **-100.5%** | **total account wipeout** (the engine does not model margin calls; a real broker would have force-liquidated well before this, but the point stands -- don't run 3x+ on a non-stop-managed book) |

Because leverage magnitude was shown not to affect win rate at all (see
above), there is no win-rate reason to run this above 1.5-2x -- only a
magnitude-of-excess-return reason, traded directly against magnitude of
worst-case loss. `leverage=1.5` was chosen as the default specifically to
stay well clear of the wipeout zone while keeping the full measured win
rate. 2x is defensible (and matches real, liquid 2x leveraged-index ETFs,
a realistic way to actually implement this); 3x+ is where this backtest's
numbers turn into genuine ruin risk and should not be used unmanaged.

## Reproducing this

```
venv\Scripts\python.exe scripts\win_rate_validation.py
```

Single-ticker run through the normal CLI:
```
python -m src.main --ticker SPY --start 2010-01-01 --end 2020-01-01 --strategies juggernaut:leverage=1.5 buy_and_hold
```
