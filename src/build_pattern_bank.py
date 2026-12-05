"""One-time (or periodic) data engineering job: download daily adjusted
closes for the configured universe over a date range and build the Pattern
Match strategy's lookup bank (see src/pattern_bank.py).

This is separate from running the strategy itself (src/pattern_strategy.py)
because it's slow (one yfinance call per ticker over ~11 years) and only
needs to be re-run when you want to extend/rebuild the historical bank, not
on every backtest.

Example:
    python -m src.build_pattern_bank --start 2010-01-01 --end 2020-12-31
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .pattern_bank import PATTERN_DAYS, build_pattern_bank, save_pattern_bank
from .signal_config import load_signal_strategies_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Pattern Match strategy's historical lookup bank.")
    parser.add_argument("--start", default="2010-01-01", help="Start date YYYY-MM-DD (default: 2010-01-01)")
    parser.add_argument("--end", default="2020-12-31", help="End date YYYY-MM-DD (default: 2020-12-31)")
    parser.add_argument("--tickers", nargs="+", default=None, help="Override the configured universe")
    parser.add_argument(
        "--out", default=None, help="Output path for the bank CSV (default: signal_strategies.pattern_match.bank_path)"
    )
    parser.add_argument(
        "--cases-out", default=None,
        help="Optional path to also save the raw per-case data (one row per ticker/day); large but useful for auditing",
    )
    args = parser.parse_args()

    config = load_signal_strategies_config()
    universe = args.tickers or config.universe
    out_path = Path(args.out or config.pattern_match.bank_path)

    print(f"Building pattern bank: {len(universe)} tickers, {args.start} to {args.end}, "
          f"vol_window={config.vol_window}, pattern_days={PATTERN_DAYS}")

    def on_ticker_done(ticker: str, n_cases: int, error: str | None) -> None:
        if error:
            print(f"  {ticker}: FAILED -- {error}")
        else:
            print(f"  {ticker}: {n_cases} cases")

    cases_df, bank_df = build_pattern_bank(
        universe, args.start, args.end, vol_window=config.vol_window,
        pattern_days=PATTERN_DAYS, on_ticker_done=on_ticker_done,
    )

    save_pattern_bank(bank_df, out_path)
    print(f"\nSaved {len(bank_df)} distinct patterns, {cases_df.shape[0]} total cases, to {out_path}")

    if args.cases_out:
        cases_path = Path(args.cases_out)
        cases_path.parent.mkdir(parents=True, exist_ok=True)
        cases_df.to_csv(cases_path, index=False)
        print(f"Saved raw cases to {cases_path}")

    if not bank_df.empty:
        covered = bank_df[bank_df["count"] >= config.pattern_match.min_matches]
        print(
            f"\n{len(covered)}/{len(bank_df)} buckets have >= {config.pattern_match.min_matches} matches "
            f"(min_matches). mean_outcome_z range: {bank_df['mean_outcome_z'].min():.3f} to "
            f"{bank_df['mean_outcome_z'].max():.3f} -- use this to sanity-check "
            f"pattern_match.up_threshold / down_threshold in config/settings.yaml."
        )


if __name__ == "__main__":
    main()
