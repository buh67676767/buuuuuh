"""Backtest runner for the Pattern Match strategy.

Same-day round trip (buy or short at today's open, exit at today's close),
exactly like Gap Rebound -- the pattern is built from the `pattern_days` days
ending YESTERDAY, so it's a forecast for TODAY, actionable at today's open.
Reuses SignalTrade/SignalBacktestResult and the logging module from
signal_backtest.py so results look and log the same way as the other two
strategies.
"""

from __future__ import annotations

import pandas as pd

from .data import load_ohlcv
from .pattern_bank import pattern_match_signal
from .signal_backtest import (
    SignalBacktestResult,
    SignalTrade,
    allocate_position_dollars,
    drop_incomplete_last_bar,
)
from .signal_config import SignalStrategiesConfig, load_signal_strategies_config
from .signal_logging import log_daily_summary, log_skip, log_trade


def _load_ticker_history(ticker: str, start: str, end: str, lookback_days: int) -> pd.DataFrame:
    start_ts = pd.Timestamp(start) - pd.Timedelta(days=int(lookback_days * 1.6) + 15)
    df = load_ohlcv(ticker, start_ts.date().isoformat(), end, "1d")
    return drop_incomplete_last_bar(df)


def _pattern_frame(df: pd.DataFrame, vol_window: int, pattern_days: int, bank: pd.DataFrame, cfg) -> pd.DataFrame:
    closes = df["close"]
    opens = df["open"]
    required = vol_window + 1 + pattern_days
    rows = []
    for i in range(required, len(df)):
        window_closes = closes.iloc[i - required : i].tolist()
        today_open = opens.iloc[i]
        today_close = closes.iloc[i]
        if pd.isna(today_open) or pd.isna(today_close) or any(pd.isna(c) for c in window_closes):
            rows.append({"date": df.index[i], "signal": "NONE", "reason": "missing or stale price data"})
            continue
        result = pattern_match_signal(
            window_closes, bank, vol_window, pattern_days, cfg.up_threshold, cfg.down_threshold, cfg.min_matches
        )
        result.update(date=df.index[i], entry_price=today_open, exit_price=today_close)
        rows.append(result)
    return pd.DataFrame(rows)


def run_pattern_strategy_backtest(
    start: str,
    end: str,
    bank: pd.DataFrame,
    config: SignalStrategiesConfig | None = None,
    universe: list[str] | None = None,
    dry_run: bool = False,
) -> SignalBacktestResult:
    """Backtest (or dry-run) Pattern Match over `universe` from `start` to `end`,
    using a precomputed `bank` (see src.pattern_bank.build_pattern_bank /
    load_pattern_bank)."""
    config = config or load_signal_strategies_config()
    cfg = config.pattern_match
    if not cfg.enabled:
        raise ValueError("pattern_match is disabled (set signal_strategies.pattern_match.enabled: true)")
    universe = universe if universe is not None else config.universe
    vol_window = config.vol_window
    required = vol_window + 1 + cfg.pattern_days

    frames: dict[str, pd.DataFrame] = {}
    for ticker in universe:
        try:
            df = _load_ticker_history(ticker, start, end, required + 10)
        except Exception as e:  # noqa: BLE001 -- any data-fetch failure is a per-ticker skip, not a crash
            log_skip("pattern_match", start, ticker, f"data load failed: {e}")
            continue
        if len(df) < required:
            log_skip("pattern_match", end, ticker, "not enough history for a full pattern window")
            continue
        frames[ticker] = _pattern_frame(df, vol_window, cfg.pattern_days, bank, cfg)

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    all_dates = sorted({d for f in frames.values() if not f.empty for d in f["date"] if start_ts <= d <= end_ts})
    by_ticker_date = {t: f.set_index("date") for t, f in frames.items() if not f.empty}

    equity = cfg.capital
    equity_curve: dict[pd.Timestamp, float] = {}
    trades: list[SignalTrade] = []
    daily_summaries: list[dict] = []

    for date in all_dates:
        checked = 0
        signal_rows: list[tuple[str, pd.Series]] = []
        skip_reasons: dict[str, int] = {}

        for ticker, frame in by_ticker_date.items():
            if date not in frame.index:
                continue
            checked += 1
            row = frame.loc[date]
            if row["signal"] in ("BUY", "SHORT"):
                signal_rows.append((ticker, row))
            elif isinstance(row.get("reason"), str):
                skip_reasons[row["reason"]] = skip_reasons.get(row["reason"], 0) + 1
                log_skip("pattern_match", date, ticker, row["reason"])

        position_dollars = allocate_position_dollars(len(signal_rows), equity, config.max_position_fraction)
        day_pnl = 0.0
        n_trades = 0

        for ticker, row in signal_rows:
            entry_price, exit_price = row["entry_price"], row["exit_price"]
            if position_dollars <= 0 or entry_price <= 0:
                continue
            shares = position_dollars / entry_price
            direction = 1 if row["signal"] == "BUY" else -1
            gross_pnl = direction * shares * (exit_price - entry_price)
            net_pnl = gross_pnl - config.transaction_cost_pct_round_trip * position_dollars

            log_trade(
                "pattern_match",
                {
                    "date": str(date.date()), "ticker": ticker, "pattern": row["pattern"],
                    "matched_pattern": row.get("matched_pattern"), "matched_exactly": row.get("matched_exactly"),
                    "match_count": row.get("match_count"), "forecast_z": row.get("forecast_z"),
                    "z": row.get("forecast_z"), "signal": row["signal"],
                    "entry_price": entry_price, "exit_price": exit_price, "shares": shares,
                    "position_dollars": position_dollars, "gross_pnl": gross_pnl, "net_pnl": net_pnl,
                },
                dry_run=dry_run,
            )

            if not dry_run:
                day_pnl += net_pnl
                n_trades += 1
                trades.append(SignalTrade(
                    date=date, exit_date=date, strategy="pattern_match", ticker=ticker, signal=row["signal"],
                    entry_price=entry_price, exit_price=exit_price, shares=shares,
                    position_dollars=position_dollars, gross_pnl=gross_pnl, net_pnl=net_pnl,
                    inputs={
                        "pattern": row["pattern"], "forecast_z": row.get("forecast_z"),
                        "match_count": row.get("match_count"),
                    },
                ))

        if not dry_run:
            equity += day_pnl
        equity_curve[date] = equity

        summary = {
            "date": str(date.date()), "checked": checked, "signals": len(signal_rows),
            "trades": n_trades, "skip_reasons": skip_reasons,
        }
        daily_summaries.append(summary)
        log_daily_summary("pattern_match", summary)

    return SignalBacktestResult(
        strategy_name="pattern_match", trades=trades,
        equity_curve=pd.Series(equity_curve, name="equity", dtype=float).sort_index(),
        daily_summaries=daily_summaries, initial_cash=cfg.capital, dry_run=dry_run,
    )
