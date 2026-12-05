"""Historical backtest runner for the Gap Rebound and Whipsaw Fade strategies.

Unlike `engine.py` (one ticker at a time, signal shifted one bar, filled at
the next bar's open), these two strategies are inherently portfolio-level
(equal-weight across every stock in the universe that signals on a given
day, capped at `max_position_fraction`) and each has its own, different
entry/exit timing:

- Gap Rebound: buy at TODAY's open, sell at TODAY's close (same bar).
- Whipsaw Fade: short at TODAY's close, cover at TOMORROW's close.

Both timings are already causal (an "open" happens before that same day's
"close"; "tomorrow" is strictly after "today"), so there's no lookahead risk
in using a bar's own open/close directly -- this module intentionally does
not reuse `engine.py`'s generic one-bar-shift simulator.

Data comes from the same `src.data.load_ohlcv` (yfinance, daily, adjusted,
locally cached) the rest of the app already uses -- there is no live/intraday
feed. Running this once a day after the market closes (pointing `end` at
today) is how "live" paper trading works here: each new day's finalized bar
is picked up exactly like a new day in a backtest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from .data import load_ohlcv
from .signal_config import SignalStrategiesConfig, load_signal_strategies_config
from .signal_logging import log_daily_summary, log_skip, log_trade
from .signal_math import gap_rebound_signal, whipsaw_fade_signal


@dataclass
class SignalTrade:
    date: pd.Timestamp  # entry date
    exit_date: pd.Timestamp
    strategy: str
    ticker: str
    signal: str  # "BUY" or "SHORT"
    entry_price: float
    exit_price: float
    shares: float
    position_dollars: float
    gross_pnl: float
    net_pnl: float
    inputs: dict = field(default_factory=dict)


@dataclass
class SignalBacktestResult:
    strategy_name: str
    trades: list[SignalTrade]
    equity_curve: pd.Series
    daily_summaries: list[dict]
    initial_cash: float
    dry_run: bool


def allocate_position_dollars(n_signals: int, capital: float, max_position_fraction: float) -> float:
    """Equal split of `capital` across `n_signals` stocks, capped at
    `max_position_fraction` of capital per position (STRATEGY_SPEC.md section 4).
    On days with fewer signals than 1/max_position_fraction, the rest stays in cash."""
    if n_signals <= 0 or capital <= 0:
        return 0.0
    equal_share = capital / n_signals
    return min(equal_share, capital * max_position_fraction)


def drop_incomplete_last_bar(df: pd.DataFrame) -> pd.DataFrame:
    """Never treat today's partial bar as a final close (spec section 6).
    Guards against `load_ohlcv` being called while the market is still open."""
    if df.empty:
        return df
    today = pd.Timestamp(datetime.now().date())
    if df.index[-1].normalize() == today:
        return df.iloc[:-1]
    return df


def _load_ticker_history(ticker: str, start: str, end: str, lookback_days: int) -> pd.DataFrame:
    start_ts = pd.Timestamp(start) - pd.Timedelta(days=int(lookback_days * 1.6) + 15)
    df = load_ohlcv(ticker, start_ts.date().isoformat(), end, "1d")
    return drop_incomplete_last_bar(df)


def _gap_rebound_frame(df: pd.DataFrame, vol_window: int, z_threshold: float) -> pd.DataFrame:
    closes = df["close"]
    opens = df["open"]
    rows = []
    for i in range(vol_window + 1, len(df)):
        window_closes = closes.iloc[i - vol_window - 1 : i].tolist()
        today_open = opens.iloc[i]
        today_close = closes.iloc[i]
        if pd.isna(today_open) or pd.isna(today_close) or any(pd.isna(c) for c in window_closes):
            rows.append({"date": df.index[i], "signal": "NONE", "reason": "missing or stale price data"})
            continue
        result = gap_rebound_signal(window_closes, today_open, vol_window, z_threshold)
        result.update(date=df.index[i], entry_price=today_open, exit_price=today_close, closes_window=window_closes)
        rows.append(result)
    return pd.DataFrame(rows)


def _whipsaw_fade_frame(df: pd.DataFrame, vol_window: int, down_threshold: float, up_threshold: float) -> pd.DataFrame:
    required = vol_window + 3
    closes = df["close"]
    rows = []
    for i in range(required - 1, len(df)):
        window_closes = closes.iloc[i - required + 1 : i + 1].tolist()
        if any(pd.isna(c) for c in window_closes):
            rows.append({"date": df.index[i], "signal": "NONE", "reason": "missing or stale price data"})
            continue
        result = whipsaw_fade_signal(window_closes, vol_window, down_threshold, up_threshold)
        has_next = i + 1 < len(df)
        result.update(
            date=df.index[i],
            entry_price=closes.iloc[i],
            exit_price=closes.iloc[i + 1] if has_next else None,
            exit_date=df.index[i + 1] if has_next else None,
            closes_window=window_closes,
        )
        rows.append(result)
    return pd.DataFrame(rows)


def run_gap_rebound_backtest(
    start: str,
    end: str,
    config: SignalStrategiesConfig | None = None,
    universe: list[str] | None = None,
    dry_run: bool = False,
) -> SignalBacktestResult:
    """Backtest (or dry-run) Gap Rebound over `universe` from `start` to `end`.

    In dry-run mode, every signal is still computed and logged, but no trade
    is simulated: `trades` is empty and `equity_curve` stays flat at `capital`.
    """
    config = config or load_signal_strategies_config()
    cfg = config.gap_rebound
    if not cfg.enabled:
        raise ValueError("gap_rebound is disabled (set signal_strategies.gap_rebound.enabled: true)")
    universe = universe if universe is not None else config.universe
    vol_window = config.vol_window

    frames: dict[str, pd.DataFrame] = {}
    for ticker in universe:
        try:
            df = _load_ticker_history(ticker, start, end, vol_window + 10)
        except Exception as e:  # noqa: BLE001 -- any data-fetch failure is a per-ticker skip, not a crash
            log_skip("gap_rebound", start, ticker, f"data load failed: {e}")
            continue
        if len(df) < vol_window + 1:
            log_skip("gap_rebound", end, ticker, "not enough history (need at least vol_window + 1 closes)")
            continue
        frames[ticker] = _gap_rebound_frame(df, vol_window, cfg.z_threshold)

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
            if row["signal"] == "BUY":
                signal_rows.append((ticker, row))
            elif isinstance(row.get("reason"), str):
                skip_reasons[row["reason"]] = skip_reasons.get(row["reason"], 0) + 1
                log_skip("gap_rebound", date, ticker, row["reason"])

        position_dollars = allocate_position_dollars(len(signal_rows), equity, config.max_position_fraction)
        day_pnl = 0.0
        n_trades = 0

        for ticker, row in signal_rows:
            entry_price, exit_price = row["entry_price"], row["exit_price"]
            if position_dollars <= 0 or entry_price <= 0:
                continue
            shares = position_dollars / entry_price
            gross_pnl = shares * (exit_price - entry_price)
            net_pnl = gross_pnl - config.transaction_cost_pct_round_trip * position_dollars

            log_trade(
                "gap_rebound",
                {
                    "date": str(date.date()), "ticker": ticker, "closes_window": row["closes_window"],
                    "gap": row["gap"], "vol": row["vol"], "z": row["z_gap"], "signal": "BUY",
                    "entry_price": entry_price, "exit_price": exit_price, "shares": shares,
                    "position_dollars": position_dollars, "gross_pnl": gross_pnl, "net_pnl": net_pnl,
                },
                dry_run=dry_run,
            )

            if not dry_run:
                day_pnl += net_pnl
                n_trades += 1
                trades.append(SignalTrade(
                    date=date, exit_date=date, strategy="gap_rebound", ticker=ticker, signal="BUY",
                    entry_price=entry_price, exit_price=exit_price, shares=shares,
                    position_dollars=position_dollars, gross_pnl=gross_pnl, net_pnl=net_pnl,
                    inputs={"gap": row["gap"], "vol": row["vol"], "z_gap": row["z_gap"]},
                ))

        if not dry_run:
            equity += day_pnl
        equity_curve[date] = equity

        summary = {
            "date": str(date.date()), "checked": checked, "signals": len(signal_rows),
            "trades": n_trades, "skip_reasons": skip_reasons,
        }
        daily_summaries.append(summary)
        log_daily_summary("gap_rebound", summary)

    return SignalBacktestResult(
        strategy_name="gap_rebound", trades=trades,
        equity_curve=pd.Series(equity_curve, name="equity", dtype=float).sort_index(),
        daily_summaries=daily_summaries, initial_cash=cfg.capital, dry_run=dry_run,
    )


def run_whipsaw_fade_backtest(
    start: str,
    end: str,
    config: SignalStrategiesConfig | None = None,
    universe: list[str] | None = None,
    dry_run: bool = False,
) -> SignalBacktestResult:
    """Backtest (or dry-run) Whipsaw Fade over `universe` from `start` to `end`.

    Positions are opened at a signal day's close and closed at the next
    trading day's close, so P&L for a trade is realized (and equity updated)
    on the EXIT day, not the entry day.
    """
    config = config or load_signal_strategies_config()
    cfg = config.whipsaw_fade
    if not cfg.enabled:
        raise ValueError("whipsaw_fade is disabled (set signal_strategies.whipsaw_fade.enabled: true)")
    universe = universe if universe is not None else config.universe
    vol_window = config.vol_window
    required = vol_window + 3

    frames: dict[str, pd.DataFrame] = {}
    for ticker in universe:
        try:
            df = _load_ticker_history(ticker, start, end, vol_window + 15)
        except Exception as e:  # noqa: BLE001 -- any data-fetch failure is a per-ticker skip, not a crash
            log_skip("whipsaw_fade", start, ticker, f"data load failed: {e}")
            continue
        if len(df) < required:
            log_skip("whipsaw_fade", end, ticker, "not enough history (need at least vol_window + 3 closes)")
            continue
        frames[ticker] = _whipsaw_fade_frame(df, vol_window, cfg.down_threshold, cfg.up_threshold)

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    all_dates = sorted({d for f in frames.values() if not f.empty for d in f["date"] if start_ts <= d <= end_ts})
    by_ticker_date = {t: f.set_index("date") for t, f in frames.items() if not f.empty}

    equity = cfg.capital
    equity_curve: dict[pd.Timestamp, float] = {}
    trades: list[SignalTrade] = []
    daily_summaries: list[dict] = []
    pending_by_exit_date: dict[pd.Timestamp, list[dict]] = {}

    for date in all_dates:
        checked = 0
        signal_rows: list[tuple[str, pd.Series]] = []
        skip_reasons: dict[str, int] = {}

        for ticker, frame in by_ticker_date.items():
            if date not in frame.index:
                continue
            checked += 1
            row = frame.loc[date]
            if row["signal"] == "SHORT":
                if pd.isna(row["exit_price"]):
                    reason = "no next trading day to exit (pending at end of range)"
                    skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                    log_skip("whipsaw_fade", date, ticker, reason)
                else:
                    signal_rows.append((ticker, row))
            elif isinstance(row.get("reason"), str):
                skip_reasons[row["reason"]] = skip_reasons.get(row["reason"], 0) + 1
                log_skip("whipsaw_fade", date, ticker, row["reason"])

        position_dollars = allocate_position_dollars(len(signal_rows), equity, config.max_position_fraction)
        n_opened = 0

        for ticker, row in signal_rows:
            entry_price = row["entry_price"]
            if position_dollars <= 0 or entry_price <= 0:
                continue
            shares = position_dollars / entry_price
            pending_by_exit_date.setdefault(row["exit_date"], []).append({
                "ticker": ticker, "entry_date": date, "entry_price": entry_price,
                "exit_price": row["exit_price"], "shares": shares, "position_dollars": position_dollars,
                "closes_window": row["closes_window"], "return_yesterday": row["return_yesterday"],
                "return_today": row["return_today"], "z_yesterday": row["z_yesterday"], "z_today": row["z_today"],
            })
            n_opened += 1

        n_closed = 0
        for info in pending_by_exit_date.pop(date, []):
            entry_price, exit_price = info["entry_price"], info["exit_price"]
            shares, position_dollars_t = info["shares"], info["position_dollars"]
            gross_pnl = shares * (entry_price - exit_price)  # short: profit when price falls
            net_pnl = gross_pnl - config.transaction_cost_pct_round_trip * position_dollars_t

            log_trade(
                "whipsaw_fade",
                {
                    "date": str(info["entry_date"].date()), "exit_date": str(date.date()),
                    "ticker": info["ticker"], "closes_window": info["closes_window"],
                    "return_yesterday": info["return_yesterday"], "return_today": info["return_today"],
                    "z_yesterday": info["z_yesterday"], "z": info["z_today"], "signal": "SHORT",
                    "entry_price": entry_price, "exit_price": exit_price, "shares": shares,
                    "position_dollars": position_dollars_t, "gross_pnl": gross_pnl, "net_pnl": net_pnl,
                },
                dry_run=dry_run,
            )

            if not dry_run:
                equity += net_pnl
                n_closed += 1
                trades.append(SignalTrade(
                    date=info["entry_date"], exit_date=date, strategy="whipsaw_fade", ticker=info["ticker"],
                    signal="SHORT", entry_price=entry_price, exit_price=exit_price, shares=shares,
                    position_dollars=position_dollars_t, gross_pnl=gross_pnl, net_pnl=net_pnl,
                    inputs={
                        "return_yesterday": info["return_yesterday"], "return_today": info["return_today"],
                        "z_yesterday": info["z_yesterday"], "z_today": info["z_today"],
                    },
                ))

        equity_curve[date] = equity
        summary = {
            "date": str(date.date()), "checked": checked, "signals": len(signal_rows),
            "trades": n_closed, "opened": n_opened, "skip_reasons": skip_reasons,
        }
        daily_summaries.append(summary)
        log_daily_summary("whipsaw_fade", summary)

    return SignalBacktestResult(
        strategy_name="whipsaw_fade", trades=trades,
        equity_curve=pd.Series(equity_curve, name="equity", dtype=float).sort_index(),
        daily_summaries=daily_summaries, initial_cash=cfg.capital, dry_run=dry_run,
    )
