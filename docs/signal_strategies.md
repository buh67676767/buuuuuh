# Gap Rebound, Whipsaw Fade, and Pattern Match

Three experimental daily strategies. **Paper trading / backtesting only --
never connect these to a real-money account.**

Gap Rebound and Whipsaw Fade are from `claude_code_handoff/STRATEGY_SPEC.md`;
both failed their 2021-2026 out-of-sample test (see spec section 8) and are
implemented to observe behaviour, not because they're expected to make
money. Pattern Match is a newer, separately-specified addition (see its own
section below) with no backtest track record at all yet -- treat it as even
more experimental than the other two.

## How this fits the app

Trading Lab is a historical backtester, not a live trading system: there is
no broker integration, no order placement, and no live/intraday price feed
anywhere in the app. So these strategies are implemented the same way --
as a historical backtest over daily adjusted OHLCV data from
`src.data.load_ohlcv` (yfinance, cached in `data/raw/`), using a bar's own
open and close rather than a live quote:

- **Gap Rebound**: buys at a day's own open, sells at that same day's close.
- **Whipsaw Fade**: shorts at a day's close, covers at the next day's close.

Both timings are already causal (a day's open happens before its own close;
"tomorrow" is strictly after "today"), so computing them directly from the
daily bar isn't lookahead -- it's just not *live*. Running
`run_signal_backtest` once a day with `--end` set to today picks up each new
finalized daily bar exactly like a new day in a backtest; that's what
"paper trading" means here. There's no way to act intraday (e.g. buy right
after today's actual 09:30 open) without a live feed, which this
implementation deliberately does not add.

Because both strategies trade a whole universe of stocks with their own
same-day/next-day timing (not one ticker shifted one bar forward), they
don't reuse `engine.py`'s single-asset simulator -- see `src/signal_backtest.py`.

## Pattern Match

**Idea:** take a stock's last 3 days of (volatility-normalized) performance,
find historical days -- for this stock or any other Nasdaq-100 stock --
that performed the same way, average how they did the *next* day, and treat
that average as today's forecast.

**The bank.** Each day's return is converted to a z-score exactly like
Whipsaw Fade already does: `z[i] = return[i] / vol[i-1]`, where `vol[i-1]`
is the sample std of the 20 returns ending the day before `i`
(`src.signal_math.rolling_z_scores`). A "case" is just 4 consecutive
z-scores: the first 3 (each rounded to the nearest integer) are the
*pattern*, the 4th is the *outcome*. `src/build_pattern_bank.py` downloads
daily adjusted closes for the configured universe over a date range (default
2010-01-01 to 2020-12-31, today's Nasdaq-100 membership applied
retroactively -- tickers with no price history in range are skipped),
builds every case for every ticker, and aggregates them by pattern into a
CSV -- one row per distinct `(p1, p2, p3)` bucket, with its match count and
average outcome -- at `data/pattern_bank/nasdaq100_2010_2020_3day_bank.csv`.
That CSV *is* the "bank/sheet": open it in Excel/Sheets and you can read off
exactly what the strategy will do for any pattern.

Rounding to the nearest integer uses Python's `round()` (round-half-to-even,
e.g. `round(0.5) == 0`, `round(1.5) == 2`), not round-half-away-from-zero --
worth knowing if you're spot-checking bucket boundaries by hand.

**Matching.** At run time (`src.pattern_bank.pattern_match_signal`), today's
own 3-day pattern (from the 3 days ending *yesterday*) is looked up in the
bank. If that exact bucket has at least `min_matches` historical cases, its
average is the forecast. If not (including patterns that never occurred in
2010-2020), the nearest bucket by Manhattan distance that *does* have enough
matches is used instead (ties broken by whichever has more matches) --
"round to the nearest bucket, or the closest one with enough history if
nothing fits exactly."

**Trade.** Same-day round trip, like Gap Rebound: BUY at today's open if the
forecast is above `up_threshold`, SHORT if below `down_threshold`, exit at
today's close. There's no backtest-derived threshold to copy (unlike the
other two strategies' spec), so the defaults (`+0.1` / `-0.1`) are a
deliberately conservative starting guess -- `build_pattern_bank` prints the
real bank's range of average outcomes when it finishes, use that to tune
`up_threshold`/`down_threshold` in config before trusting any result.

**Building/rebuilding the bank** (slow -- one download per ticker over ~11
years; run it once, not per backtest):

```bash
python -m src.build_pattern_bank --start 2010-01-01 --end 2020-12-31
```

Pattern Match is **disabled by default** (`pattern_match.enabled: false`)
specifically because it needs this bank built first -- turning it on without
one will raise a clear "no pattern bank" error rather than silently doing
nothing.

## Turning a strategy on or off

Edit `config/settings.yaml`:

```yaml
signal_strategies:
  gap_rebound:
    enabled: true   # or false
  whipsaw_fade:
    enabled: true   # or false
  pattern_match:
    enabled: false  # or true, once you've built a bank
```

Each strategy runs (and can be backtested) completely independently.

## Configuration

Every setting from spec section 5 lives under `signal_strategies:` in
`config/settings.yaml` (defaults shown):

| Setting | Default | Notes |
|---|---|---|
| `universe` | Nasdaq-100 snapshot (`src/signal_config.py`) | any list of US tickers; `[]` in the YAML means "use the built-in snapshot" |
| `gap_rebound.enabled` | `true` | |
| `gap_rebound.capital` | `10000` | set this to the amount you want this strategy to paper-trade with |
| `gap_rebound.z_threshold` | `-1.0` | buy if `z_gap` below this |
| `whipsaw_fade.enabled` | `true` | |
| `whipsaw_fade.capital` | `10000` | set this to the amount you want this strategy to paper-trade with |
| `whipsaw_fade.down_threshold` | `-1.0` | yesterday's `z` must be below this |
| `whipsaw_fade.up_threshold` | `1.0` | today's `z` must be above this |
| `whipsaw_fade.decision_time_et` | `"15:50"` | informational only -- see "What's not implemented" below |
| `pattern_match.enabled` | `false` | off until you build a bank -- see "Pattern Match" above |
| `pattern_match.capital` | `10000` | set this to the amount you want this strategy to paper-trade with |
| `pattern_match.pattern_days` | `3` | days of history that form a pattern |
| `pattern_match.up_threshold` | `0.1` | buy if the matched bucket's avg next-day z is above this |
| `pattern_match.down_threshold` | `-0.1` | short if the matched bucket's avg next-day z is below this |
| `pattern_match.min_matches` | `30` | a bucket needs at least this many historical cases to be trusted |
| `pattern_match.bank_path` | `data/pattern_bank/nasdaq100_2010_2020_3day_bank.csv` | where `build_pattern_bank` writes to and the strategy reads from |
| `vol_window` | `20` | returns used for volatility |
| `max_position_fraction` | `0.25` | `1.0` reproduces the ungated backtest |

One extra knob not in the spec's table: `transaction_cost_pct_round_trip`
(default `0.001`), matching the 0.10%-per-round-trip cost assumption in
spec section 8, applied once per trade's notional -- Pattern Match uses it too.

The Nasdaq-100 list in `src/signal_config.py` is a snapshot -- refresh it
(or set `universe` explicitly) as membership changes.

## Running it

```bash
# Backtest both strategies over a date range
python -m src.run_signal_backtest --start 2023-01-01 --end 2024-12-31

# One strategy, a custom universe
python -m src.run_signal_backtest --start 2024-01-01 --end 2024-12-31 \
    --strategy gap_rebound --tickers AAPL MSFT NVDA

# Dry run: compute and log signals without simulating any trades
python -m src.run_signal_backtest --start 2026-09-01 --end 2026-11-01 --dry-run

# "Daily update": extend the log with the latest finalized day
python -m src.run_signal_backtest --start 2026-10-01 --end "$(date +%F)"
```

A disabled strategy is skipped with a message rather than erroring, so
`--strategy all` (the default) is safe to run even if some are turned off
in config.

## Logging (spec section 7)

Every signal that actually fires is written to:

- `data/logs/<strategy>_signals.jsonl` -- one JSON line per trade: date,
  ticker, the closes window used, computed gap/vol/z, signal, entry price,
  exit price, shares, position size, gross and net P&L, and a `dry_run` flag.
- `data/logs/<strategy>_daily_summary.jsonl` -- one line per day: stocks
  checked, signals, trades, and a count of skip reasons (insufficient
  history, zero volatility, missing data).
- `data/logs/signal_strategies.log` -- the same events as readable text.

Days/stocks with no signal aren't logged individually (per spec), only
counted in the daily summary.

## Dry-run mode

`--dry-run` (or `dry_run=True` on `run_gap_rebound_backtest` /
`run_whipsaw_fade_backtest`) computes and logs every signal exactly as
above, but never updates the simulated position/equity -- `trades` comes
back empty and the equity curve stays flat. Use it to sanity-check signals
on a new universe or date range before trusting the P&L simulation.

## What's not implemented exactly as spec'd

- **Intended vs. actual fill price/time** (spec section 2's note about the
  backtest buying at the exact open vs. a live fill moments later): there is
  no live execution here, so there's only one price per fill -- the
  historical bar's own open/close. Nothing to compare.
- **Official market calendar / early closes** (section 6): not handled
  explicitly. In practice this falls out for free, since `yfinance`'s daily
  bars already only exist for actual trading days -- there's no separate
  holiday list or early-close detector.
- **"Shorting not available for a stock"** (section 6): doesn't apply --
  there's no broker, so "short" is just a signed position in the internal
  simulation, always available.
- **Split/dividend consistency across data loads** (section 6): each run
  reloads the full window rather than appending, as the spec asks, but
  `src/data.py`'s on-disk cache (keyed by ticker/date-range) could still
  return a stale pre-split file if one was cached before a later split --
  an existing limitation of the app's caching, not something new here.
- **Position-sizing capital base**: the spec doesn't specify whether a
  strategy's "capital" compounds with gains/losses or stays fixed. This
  implementation compounds (sizes each day's positions off current
  simulated equity), matching how `engine.py` already sizes the rest of
  the app's backtests.
- **Pattern Match's historical universe is survivorship-biased** (by
  choice -- see above): today's Nasdaq-100 list applied back to 2010-2020,
  not actual point-in-time membership. Stocks that were in the index back
  then but aren't now are missing from the bank entirely; stocks that
  didn't exist yet (IPOs after their window starts) are skipped for the
  years before they existed.
