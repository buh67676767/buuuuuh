# Trading Lab

> Backtest trading strategies against real historical market data, with a no-lookahead engine, and get results fed back as a comparison table + equity curve plot.

## Overview

Describe a strategy idea, it gets implemented as a `Strategy` subclass, and the
engine runs it bar-by-bar over historical OHLCV data — a strategy's signal for
bar *i* may only use data up to bar *i*, and the engine fills at bar *i+1*'s
open, so results can't be inflated by accidentally peeking at the future.

Built-in strategies: `buy_and_hold`, `sma_cross`, `rsi_mean_reversion`,
`bollinger_breakout`, `bollinger_breakout_short`, `voltarget_buyhold`,
`trend_voltarget`, `ts_momentum`, `zscore_meanrev`, `ensemble`,
`juggernaut`, `colossus`. The middle five support continuous (not just
-1/0/1) position sizing for volatility-targeted and leveraged exposure --
see [`docs/vol_target_research.md`](docs/vol_target_research.md) for a
pre-2020 research pass that benchmarks them against average hedge fund
returns.

**`juggernaut`** is the lab's magnum opus so far: constant leverage, always
long, no trend filter or vol targeting at all. It was the only design (out
of a dozen tried) that beat plain buy-and-hold's *total return* on ~9 out
of 10 independent (ticker, time-window) trials across 2,336 held-out tests
-- every attempt at risk management (trend filters, vol targeting,
drawdown stops) scored worse on that specific metric. It also loses by
more than buy-and-hold on the trials it does lose, since leverage cuts
both ways -- see [`docs/win_rate_research.md`](docs/win_rate_research.md)
for the full methodology, the designs that were rejected, and the
tail-risk numbers before using `leverage` above the 1.5 default.

**`colossus`** goes a step further: same 1.5x floor as Juggernaut (never
*less* exposed, bar for bar), plus a leverage ratchet that permanently adds
more exposure on top -- never below -- each time the trial's own smoothed
cumulative gain crosses another threshold, capped at 2.0x. On the same
2,336-trial harness, it beats plain buy-and-hold's total return on ~87% of
trials *and* beats Juggernaut(1.5)'s own total return on ~82% of those same
trials -- it is not just "more leverage" (magnitude alone was shown not to
change which trials win); it wins by adding exposure selectively, after a
trial is already compounding gains. It also loses by more than Juggernaut
in the one real crash window tested, for the same reason in reverse -- see
[`docs/colossus_research.md`](docs/colossus_research.md) for the full
methodology and that trade-off.

To run Colossus automatically against a real, updating market (a paper
-- fake-money, by default -- Alpaca account) instead of only backtesting
it, see [`docs/live_trading.md`](docs/live_trading.md).

Three more, portfolio-level daily strategies -- `gap_rebound`, `whipsaw_fade`,
and `pattern_match` -- are backtested separately via
`python -m src.run_signal_backtest`; see
[`docs/signal_strategies.md`](docs/signal_strategies.md). Paper-trading /
backtest only, experimental -- each one can be enabled/disabled independently
in `config/settings.yaml`. `pattern_match` needs a historical lookup bank
built first: `python -m src.build_pattern_bank`.

## Setup

```bash
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

## Usage

```bash
python -m src.main --ticker AAPL --start 2019-01-01 --end 2024-12-31 \
    --strategies sma_cross:fast=20,slow=50 rsi_mean_reversion:period=14 bollinger_breakout:period=20,num_std=2
```

This prints a comparison table (total return, CAGR, Sharpe, max drawdown, win
rate, profit factor) across all listed strategies plus a `buy_and_hold`
baseline, and saves an equity-curve plot to `data/processed/<TICKER>_equity.png`.

Add `--cash`, `--commission`, `--slippage` to tune starting capital and trading
costs. Historical data is cached in `data/raw/` after the first download.

## Project Structure

```
├── src/           # data loading, strategies, engine, metrics, CLI
├── tests/         # engine correctness tests (incl. a no-lookahead guard test)
├── docs/          # project documentation
├── config/        # default backtest settings
├── scripts/       # utility and automation scripts
├── data/          # cached raw OHLCV + processed outputs (plots)
├── models/        # (unused for now)
├── notebooks/     # Jupyter notebooks for exploration
└── CLAUDE.md      # AI assistant instructions for this project
```

## Status

- [x] Initial setup
- [x] Core implementation (data, engine, strategies, metrics, CLI)
- [x] Tests passing
- [ ] More strategies / asset classes (crypto, forex)
