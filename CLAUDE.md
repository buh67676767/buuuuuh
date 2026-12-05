# Project Instructions

## About
A backtesting lab for trying out trading strategies against real historical market
data without lookahead bias. Strategies produce a signal per bar using only data up
to that bar; the engine shifts execution to the next bar's open, so no strategy can
"see the future" even by accident. Used to compare strategies (returns, Sharpe, max
drawdown, win rate) before ever risking real money.

## Tech Stack
- Python 3.11+
- pandas / numpy for data handling
- yfinance for historical OHLCV data (cached locally in `data/raw/`)
- matplotlib for equity curve plots
- pytest for tests

## Conventions
- Use type hints on all function signatures
- Write docstrings for public functions
- Tests go in `tests/` mirroring `src/` structure
- Config values go in `config/settings.yaml`, not hardcoded
- Any new strategy: subclass `Strategy` in `src/strategies.py`, implement
  `generate_signals(df) -> pd.Series`, and register it in `STRATEGY_REGISTRY`.
  Most strategies return values in {-1, 0, 1}, but the engine treats the
  value as "fraction of equity" generically, so continuous/leveraged sizing
  (e.g. volatility targeting) is also valid -- see `VolTargetBuyHold` for an
  example. Signals must only use data up to the current row (no
  forward-looking `.shift(-n)`, no computing stats over the full series and
  indexing backward). If a signal changes continuously rather than in
  discrete steps, check realistic turnover/costs -- `_simulate` rebalances
  on every bar where the target changes, so a signal that drifts every bar
  can lose its entire edge to commission/slippage (see the pitfall noted in
  `docs/vol_target_research.md`); prefer discrete entry/exit thresholds
  (hysteresis) for mean-reversion-style signals.
- The engine (`src/engine.py`) already shifts signals one bar forward before
  filling — don't duplicate that lag inside a strategy.

## Key Files
- `src/data.py` - historical OHLCV loading + local CSV cache
- `src/strategies.py` - strategy definitions + registry
- `src/engine.py` - no-lookahead backtest engine (fills, commission, slippage, P&L)
- `src/metrics.py` - performance stats (CAGR, Sharpe, max drawdown, win rate, etc.)
- `src/main.py` - CLI to run and compare strategies
- `config/settings.yaml` - default cash/commission/slippage, plus `signal_strategies:` config
- `src/signal_math.py`, `src/signal_backtest.py`, `src/run_signal_backtest.py` - Gap
  Rebound / Whipsaw Fade (portfolio-level, own entry/exit timing); see
  `docs/signal_strategies.md`
- `src/pattern_bank.py`, `src/build_pattern_bank.py`, `src/pattern_strategy.py` - Pattern
  Match (historical pattern-matching strategy + its lookup bank); see
  `docs/signal_strategies.md`
- `src/strategies.py::Juggernaut` ("juggernaut" in the registry) - constant
  leverage, always invested, no timing of any kind. Found to beat plain
  buy-and-hold's total return on ~9/10 independent (ticker, window) trials
  -- every risk-managed alternative tried scored worse on that metric; see
  `docs/win_rate_research.md` and `scripts/win_rate_lab.py` /
  `scripts/win_rate_validation.py`. It is a real trade-off (bigger losses
  on the trials it does lose), not a free lunch -- read the doc before
  raising `leverage` past its 1.5 default.
- `src/strategies.py::Colossus` ("colossus" in the registry) - Juggernaut's
  1.5x floor plus a leverage ratchet that only ever adds exposure on top
  (never below), unlocked by the trial's own realized, smoothed gains,
  capped at 2.0x. Beats buy-and-hold on ~87% and beats Juggernaut(1.5)
  itself on ~82% of the same 2,336-trial harness -- see
  `docs/colossus_research.md` and `scripts/colossus_validation.py`. Trade-off:
  it loses by more than Juggernaut in a real crash that follows a run-up
  (ratchets up leverage right before the reversal) -- read the doc before
  raising `max_leverage` past its 2.0 default.
- `src/live_trading.py` - automates Colossus against a real (paper by
  default) Alpaca account: checks the account once, recomputes Colossus's
  current target leverage from price history since this account's own
  persisted entry date (`data/colossus_live_state.json`), rebalances if
  drifted past a band, meant to run on a daily schedule. Defaults to
  Alpaca's paper endpoint; going live requires both `paper=False` and
  `ALPACA_CONFIRM_LIVE=yes-i-understand` in the environment. See
  `docs/live_trading.md` for full setup (API keys, Task Scheduler, resetting
  the ratchet's anchor date).

## Commands
- Run a backtest: `python -m src.main --ticker AAPL --start 2019-01-01 --end 2024-12-31 --strategies sma_cross:fast=20,slow=50 rsi_mean_reversion:period=14`
- Run Gap Rebound / Whipsaw Fade / Pattern Match: `python -m src.run_signal_backtest --start 2023-01-01 --end 2024-12-31`
- Build the Pattern Match bank: `python -m src.build_pattern_bank --start 2010-01-01 --end 2020-12-31`
- Rebalance a live (paper by default) Alpaca account to Colossus's current target: `python -m src.live_trading --symbol SPY --dry-run` (drop `--dry-run` to actually submit); see `docs/live_trading.md`
- Reproduce the Colossus validation numbers: `python scripts/colossus_validation.py`
- Test: `pytest tests/`
- Lint: `ruff check src/`
