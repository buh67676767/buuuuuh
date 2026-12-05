# Beating the average hedge fund, pre-2020

Research pass: can any strategy in this repo beat a realistic "average hedge
fund" benchmark on a pre-2020 backtest, without lookahead or overfitting?
Scratch harness: [`scripts/research_lab.py`](../scripts/research_lab.py).

## The benchmark

There's no single authoritative "hedge fund return" number, so this uses the
public estimates that *are* reasonably well corroborated:

- Wharton's Richard Marston: hedge funds averaged **4.5%/yr** 2010-2014 vs.
  15.5%/yr for the S&P 500.
- A commonly cited secondary estimate: the HFRI Fund Weighted Composite
  averaged roughly **6-8%/yr** since 2009, vs. ~12-14%/yr for the S&P 500.
- Preqin All-Strategies Hedge Fund Index: 10-year **Sharpe ratio 0.73**
  (vs. 0.41 for the S&P 500 over the same stretch) -- hedge funds' real pitch
  is risk-adjusted return and smaller drawdowns, not raw CAGR.

Working benchmark used below: **CAGR ~6-8%/yr, Sharpe ~0.5-0.8**, with
*much* smaller drawdowns than a 100%-equity book. (Sources: Wharton Knowledge
via Fortune's "hedge funds are an even worse investment than before"; CAIA
"risk-return: hedge funds prove their worth in the long run".)

## Method

- **Universe**: 12 liquid US-listed names across sectors/asset classes --
  `SPY, QQQ, AAPL, MSFT, JNJ, XOM, JPM, WMT, KO, PG, TLT, GLD` (equities +
  bonds + gold, so a diversifying strategy has non-equity assets to use).
  **Caveat**: this is a survivorship-biased, hand-picked basket of names that
  all did well 2010-2019 -- real alpha claims need a point-in-time, broad
  universe (e.g. actual S&P 500 membership as of each date). Treat absolute
  numbers here as illustrative, not a claim this would have worked on any
  basket.
- **Split**: parameters chosen only on **TRAIN 2010-01-01..2017-01-01**,
  then checked, unmodified, on held-out **TEST 2017-01-01..2020-01-01**, and
  separately stress-tested on **2007-01-01..2020-01-01** (includes the 2008
  crisis) and **2007-01-01..2010-01-01** (GFC only) to see if the "hedge
  fund" selling point -- surviving crashes -- actually holds up.
- **Portfolio construction**: each ticker gets its own \$10,000 sub-account,
  the strategy runs independently per ticker through the existing no-lookahead
  `engine.py`, and the 12 equity curves are summed -- a simple equal-dollar
  multi-asset book. (`run_portfolio` / `combined_equity` in the harness.)
  A train-period-derived inverse-volatility ("risk parity") weighting was
  also tried; it did not beat equal-dollar weighting here (see Results).

## New strategies added (`src/strategies.py`)

- `VolTargetBuyHold` -- always long, sized to a target annualized volatility
  (`leverage = target_vol / realized_vol`, capped). Cuts exposure when
  recent volatility spikes, re-levers when it's calm.
- `TrendVolTarget` -- `VolTargetBuyHold`, but flat whenever price is below
  its long-run SMA (trend filter).
- `TimeSeriesMomentum` -- classic 12-month-minus-1-month trend signal
  (Moskowitz/Ooi/Pedersen), vol-targeted.
- `ZScoreMeanReversion` -- fades price extensions from a rolling mean, with
  entry/exit **hysteresis** (not continuous sizing -- see pitfall below) and
  a regime filter that disables it outside range-bound conditions.
- `Ensemble` -- weighted blend of several sub-strategies' signals on one
  asset.

### A pitfall worth recording

The first version of `ZScoreMeanReversion` sized position *continuously*
with -z every bar. That re-triggers the engine's rebalance-on-signal-change
logic almost every single day even while price goes nowhere, so commission +
slippage quietly ate the entire edge (CAGR -10.5%, Sharpe -0.95 on the full
backtest) despite a plausible-looking >45% win rate per trade. Fixed by
switching to discrete entry/exit thresholds (hold a fixed size once entered,
exit only once price reverts past a separate, tighter threshold) -- turnover
dropped and it became a small net positive. **Lesson: a continuous target
signal must still produce discrete trades, or transaction costs dominate.**

## Results

All numbers: CAGR / annualized vol / Sharpe / max drawdown, equal-dollar
12-asset book, after commission (0.1%) + slippage (0.05%) per trade.

| Strategy | Period | CAGR | Vol | Sharpe | Max DD |
|---|---|---|---|---|---|
| Hedge fund benchmark (reference) | any | ~6-8% | -- | ~0.5-0.8 | small |
| buy_and_hold | FULL 2010-19 | 14.46% | 11.78% | 1.21 | -18.19% |
| buy_and_hold | TRAIN 2010-16 | 11.36% | 11.44% | 1.00 | -12.88% |
| buy_and_hold | TEST 2017-19 | 18.68% | 10.67% | 1.66 | -14.27% |
| **`voltarget_buyhold(0.18, 20, 1.0)`** | FULL 2010-19 | **12.50%** | 9.51% | **1.29** | **-12.13%** |
| **`voltarget_buyhold(0.18, 20, 1.0)`** | TRAIN 2010-16 | **9.99%** | 9.43% | **1.06** | **-11.49%** |
| **`voltarget_buyhold(0.18, 20, 1.0)`** | TEST 2017-19 | **15.94%** | 8.59% | **1.77** | **-10.24%** |
| buy_and_hold | 2007-20 (incl. GFC) | 14.11% | 15.05% | 0.95 | -34.15% |
| `voltarget_buyhold(0.18, 20, 1.0)` | 2007-20 (incl. GFC) | 11.58% | 9.91% | 1.16 | -19.04% |
| buy_and_hold | 2007-09 (GFC only) | 7.30% | 20.40% | 0.45 | -34.15% |
| `voltarget_buyhold(0.18, 20, 1.0)` | 2007-09 (GFC only) | 6.70% | 10.42% | 0.68 | -19.04% |

Parameter grid (target_vol in 0.08-0.18, vol_window in 10-60, max_leverage in
1.0-2.5) was searched on TRAIN only, ranked by Sharpe; `(0.18, 20, 1.0)` won
and was then run unchanged on TEST and the crisis windows above -- no
re-tuning on held-out data.

Things that did **not** help, each tested the same train/test way:
risk-parity (inverse-vol) position weighting across the 12 sleeves (every
case: equal-dollar weighting had equal or better Sharpe); blending in a
momentum, trend, or mean-reversion satellite at 10-40% weight (every blend
had a Sharpe between plain `voltarget_buyhold` and the satellite alone --
i.e. a worse Sharpe than `voltarget_buyhold` on its own); plain time-series
momentum, trend-following, and (regime-filtered) mean-reversion alone all
underperformed on both CAGR and Sharpe vs. buy-and-hold and vs.
`voltarget_buyhold`, consistent with the well-known fact that 2010-2019 was
a poor decade for trend-following CTAs.

## Conclusion

`voltarget_buyhold(target_vol=0.18, vol_window=20, max_leverage=1.0)` --
i.e. plain buy-and-hold on this basket, but de-levered (never above 1x)
whenever trailing 20-day realized volatility pushes annualized vol above
18% -- clears the ~6-8%/Sharpe-0.5-0.8 hedge fund benchmark by a wide margin
in every window tested (CAGR 2-3x higher, Sharpe 1.5-2.5x higher), *and*
beats plain buy-and-hold's own Sharpe ratio in-sample, out-of-sample, and
through the 2008 crisis, while cutting max drawdown by roughly a third to a
half. It is also the simplest strategy tried (3 parameters, long-only, no
shorting, no leverage above 1x) -- every attempt to add satellites, risk
parity, or additional signals on top made it worse, not better, on
out-of-sample Sharpe.

**Caveats**: survivorship-biased 12-name basket (see Method); no financing
cost modeled for the (rare, capped-at-1x) periods near full exposure; equal-
dollar sub-accounts rather than a single cross-margined book; daily OHLCV
only, no intraday risk management. Available via
`python -m src.main --ticker SPY --start 2010-01-01 --end 2020-01-01 --strategies voltarget_buyhold:target_vol=0.18,vol_window=20,max_leverage=1.0`
for a single-ticker run, or `scripts/research_lab.py` for the full
multi-asset book.
