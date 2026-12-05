"""CLI for the Gap Rebound, Whipsaw Fade, and Pattern Match signal strategies.

Examples:
    # Backtest all enabled strategies over 2023-2024, using config/settings.yaml for the rest
    python -m src.run_signal_backtest --start 2023-01-01 --end 2024-12-31

    # Dry run: compute and log today's signals without simulating any trades
    python -m src.run_signal_backtest --start 2026-09-01 --end 2026-11-01 --dry-run

    # One strategy only, a custom universe
    python -m src.run_signal_backtest --start 2024-01-01 --end 2024-12-31 \\
        --strategy gap_rebound --tickers AAPL MSFT NVDA

Pattern Match additionally requires a prebuilt lookup bank -- build one first
with `python -m src.build_pattern_bank` (see docs/signal_strategies.md).

There is no live intraday feed (see docs/signal_strategies.md) -- running
this once a day with `--end` set to today picks up each new finalized daily
bar exactly like a new day in a backtest, which is how "live" paper trading
works here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tabulate import tabulate

from .pattern_bank import load_pattern_bank
from .pattern_strategy import run_pattern_strategy_backtest
from .signal_backtest import (
    SignalBacktestResult,
    run_gap_rebound_backtest,
    run_whipsaw_fade_backtest,
)
from .signal_config import load_signal_strategies_config


def _summarize(result: SignalBacktestResult) -> dict:
    wins = [t for t in result.trades if t.net_pnl > 0]
    final_equity = result.equity_curve.iloc[-1] if len(result.equity_curve) else result.initial_cash
    return {
        "strategy": result.strategy_name,
        "mode": "dry-run (signals only)" if result.dry_run else "simulated",
        "trading_days": len(result.equity_curve),
        "trades": len(result.trades),
        "win_rate_pct": round(100 * len(wins) / len(result.trades), 1) if result.trades else float("nan"),
        "net_pnl": round(final_equity - result.initial_cash, 2),
        "final_equity": round(final_equity, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Gap Rebound / Whipsaw Fade / Pattern Match signal strategies.")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD (use today's date for a daily update)")
    parser.add_argument(
        "--strategy", choices=["gap_rebound", "whipsaw_fade", "pattern_match", "all"], default="all",
        help="Which strategy to run (default: all, respecting each one's 'enabled' setting)",
    )
    parser.add_argument("--tickers", nargs="+", default=None, help="Override the configured universe")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Compute and log signals without simulating any trades (STRATEGY_SPEC.md section 6)",
    )
    args = parser.parse_args()

    config = load_signal_strategies_config()
    rows = []

    if args.strategy in ("gap_rebound", "all"):
        if config.gap_rebound.enabled:
            result = run_gap_rebound_backtest(
                args.start, args.end, config=config, universe=args.tickers, dry_run=args.dry_run
            )
            rows.append(_summarize(result))
        else:
            print("gap_rebound is disabled in config (signal_strategies.gap_rebound.enabled: false) -- skipping.")

    if args.strategy in ("whipsaw_fade", "all"):
        if config.whipsaw_fade.enabled:
            result = run_whipsaw_fade_backtest(
                args.start, args.end, config=config, universe=args.tickers, dry_run=args.dry_run
            )
            rows.append(_summarize(result))
        else:
            print("whipsaw_fade is disabled in config (signal_strategies.whipsaw_fade.enabled: false) -- skipping.")

    if args.strategy in ("pattern_match", "all"):
        if config.pattern_match.enabled:
            try:
                bank = load_pattern_bank(Path(config.pattern_match.bank_path))
            except FileNotFoundError as e:
                print(str(e))
            else:
                result = run_pattern_strategy_backtest(
                    args.start, args.end, bank, config=config, universe=args.tickers, dry_run=args.dry_run
                )
                rows.append(_summarize(result))
        else:
            print("pattern_match is disabled in config (signal_strategies.pattern_match.enabled: false) -- skipping.")

    if rows:
        print()
        print(tabulate(rows, headers="keys", tablefmt="github"))
    print("\nLogs written to data/logs/ (signal_strategies.log, *_signals.jsonl, *_daily_summary.jsonl)")


if __name__ == "__main__":
    main()
