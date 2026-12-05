"""The "pattern bank": a lookup table of {3-day z-score pattern -> average
next-day outcome}, built once from historical data and then queried live by
the Pattern Match strategy (src/pattern_strategy.py).

A "case" is 4 consecutive per-day z-scores (src.signal_math.rolling_z_scores):
the first 3 form the pattern (each rounded to the nearest integer), the 4th
is the outcome -- so a historical case for day D is just the pattern from
days [D-3, D-2, D-1] and the actual z-score of day D itself. Cases are
pooled across every stock in the universe and grouped by pattern, since the
z-score is already volatility-normalized (comparable across stocks).

The bank is saved as a CSV -- one row per distinct pattern -- so it's a
literal spreadsheet you can open and inspect, not just an internal data
structure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .data import load_ohlcv
from .signal_math import DEFAULT_VOL_WINDOW, daily_returns, rolling_z_scores

PATTERN_DAYS = 3

BANK_COLUMNS = ["p1", "p2", "p3", "count", "mean_outcome_z", "std_outcome_z", "mean_outcome_return"]
CASE_COLUMNS = ["ticker", "date", "p1", "p2", "p3", "outcome_z", "outcome_return"]


def bucket(z: float) -> int:
    """Round a z-score to the nearest integer bucket (standard rounding)."""
    return round(z)


@dataclass
class PatternCase:
    ticker: str
    date: pd.Timestamp
    pattern: tuple[int, int, int]
    outcome_z: float
    outcome_return: float


def build_cases_for_ticker(
    ticker: str,
    closes: pd.Series,
    vol_window: int = DEFAULT_VOL_WINDOW,
    pattern_days: int = PATTERN_DAYS,
) -> list[PatternCase]:
    """One case per day D with a full pattern (days D-pattern_days..D-1) and a
    defined outcome (day D's own z-score)."""
    values = closes.tolist()
    z = rolling_z_scores(values, vol_window)
    returns = [None] + daily_returns(values)  # align with `closes`/`z`: returns[i] is day i's return
    cases: list[PatternCase] = []
    for i in range(pattern_days, len(values)):
        window = z[i - pattern_days : i]
        outcome_z = z[i]
        if outcome_z is None or any(v is None for v in window):
            continue
        pattern = tuple(bucket(v) for v in window)
        cases.append(
            PatternCase(
                ticker=ticker, date=closes.index[i], pattern=pattern,
                outcome_z=outcome_z, outcome_return=returns[i],
            )
        )
    return cases


def build_pattern_bank(
    universe: list[str],
    start: str,
    end: str,
    vol_window: int = DEFAULT_VOL_WINDOW,
    pattern_days: int = PATTERN_DAYS,
    on_ticker_done=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download `universe`'s daily adjusted closes from `start` to `end` (plus
    warm-up lookback) and build (cases_df, bank_df).

    cases_df: one row per (ticker, date) case -- the raw material, kept for
        transparency/debugging.
    bank_df: one row per distinct pattern, aggregated across every ticker --
        this is what the strategy actually looks up at run time.

    Tickers with no data in range (e.g. not yet listed) are skipped; `on_ticker_done(ticker, n_cases, error)`
    is called after each ticker if provided, for progress reporting.
    """
    lookback_days = (vol_window + pattern_days + 5) * 2 + 15
    start_ts = pd.Timestamp(start) - pd.Timedelta(days=lookback_days)

    all_cases: list[PatternCase] = []
    for ticker in universe:
        error = None
        n_cases = 0
        try:
            # Fetch from start_ts (a warm-up buffer before `start`) so the first few days
            # in [start, end] have enough prior history for a valid pattern; cases are
            # filtered down to [start, end] below, after the z-scores are computed.
            df = load_ohlcv(ticker, start_ts.date().isoformat(), end, "1d")
            cases = build_cases_for_ticker(ticker, df["close"], vol_window, pattern_days)
            cases = [c for c in cases if pd.Timestamp(start) <= c.date <= pd.Timestamp(end)]
            all_cases.extend(cases)
            n_cases = len(cases)
        except Exception as e:  # noqa: BLE001 -- any data-fetch failure is a per-ticker skip, not a crash
            error = str(e)
        if on_ticker_done:
            on_ticker_done(ticker, n_cases, error)

    cases_df = pd.DataFrame(
        [
            {
                "ticker": c.ticker, "date": c.date.date().isoformat(),
                "p1": c.pattern[0], "p2": c.pattern[1], "p3": c.pattern[2],
                "outcome_z": c.outcome_z, "outcome_return": c.outcome_return,
            }
            for c in all_cases
        ],
        columns=CASE_COLUMNS,
    )

    if cases_df.empty:
        bank_df = pd.DataFrame(columns=BANK_COLUMNS)
    else:
        grouped = cases_df.groupby(["p1", "p2", "p3"])["outcome_z"]
        bank_df = grouped.agg(count="count", mean_outcome_z="mean", std_outcome_z="std").reset_index()
        bank_df["std_outcome_z"] = bank_df["std_outcome_z"].fillna(0.0)
        mean_return = cases_df.groupby(["p1", "p2", "p3"])["outcome_return"].mean()
        bank_df = bank_df.merge(mean_return.rename("mean_outcome_return"), on=["p1", "p2", "p3"])
        bank_df = bank_df.sort_values(["count"], ascending=False).reset_index(drop=True)

    return cases_df, bank_df


def save_pattern_bank(bank_df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bank_df.to_csv(path, index=False)


def load_pattern_bank(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No pattern bank at {path}. Build one first: "
            f"python -m src.build_pattern_bank --start 2010-01-01 --end 2020-12-31"
        )
    return pd.read_csv(path)


def lookup_pattern(bank: pd.DataFrame, pattern: tuple[int, int, int], min_matches: int) -> dict:
    """Exact bucket if it has >= min_matches cases; otherwise the nearest
    bucket (Manhattan distance) that does, preferring more matches on ties.
    Returns count=0 / matched_pattern=None if no bucket anywhere qualifies."""
    if bank.empty:
        return {"pattern": pattern, "matched_pattern": None, "matched_exactly": False,
                "distance": None, "count": 0, "mean_outcome_z": None, "mean_outcome_return": None}

    exact = bank[(bank["p1"] == pattern[0]) & (bank["p2"] == pattern[1]) & (bank["p3"] == pattern[2])]
    if not exact.empty and exact.iloc[0]["count"] >= min_matches:
        row = exact.iloc[0]
        return {
            "pattern": pattern, "matched_pattern": pattern, "matched_exactly": True, "distance": 0,
            "count": int(row["count"]), "mean_outcome_z": float(row["mean_outcome_z"]),
            "mean_outcome_return": float(row["mean_outcome_return"]),
        }

    candidates = bank[bank["count"] >= min_matches]
    if candidates.empty:
        return {"pattern": pattern, "matched_pattern": None, "matched_exactly": False,
                "distance": None, "count": 0, "mean_outcome_z": None, "mean_outcome_return": None}

    distance = (
        (candidates["p1"] - pattern[0]).abs()
        + (candidates["p2"] - pattern[1]).abs()
        + (candidates["p3"] - pattern[2]).abs()
    )
    candidates = candidates.assign(_distance=distance).sort_values(["_distance", "count"], ascending=[True, False])
    best = candidates.iloc[0]
    matched_pattern = (int(best["p1"]), int(best["p2"]), int(best["p3"]))
    return {
        "pattern": pattern, "matched_pattern": matched_pattern,
        "matched_exactly": matched_pattern == pattern, "distance": int(best["_distance"]),
        "count": int(best["count"]), "mean_outcome_z": float(best["mean_outcome_z"]),
        "mean_outcome_return": float(best["mean_outcome_return"]),
    }


def pattern_match_signal(
    closes: list[float],
    bank: pd.DataFrame,
    vol_window: int = DEFAULT_VOL_WINDOW,
    pattern_days: int = PATTERN_DAYS,
    up_threshold: float = 0.1,
    down_threshold: float = -0.1,
    min_matches: int = 30,
) -> dict:
    """PATTERN MATCH (buy or short at the open, exit at the close of the same day).

    closes: the last `vol_window + 1 + pattern_days` daily closes, oldest
        first, the last one being YESTERDAY's close (the pattern is built
        from the `pattern_days` days ending yesterday, to forecast TODAY).

    Looks up the matching bucket in `bank` (see build_pattern_bank /
    lookup_pattern) and signals BUY if its average historical next-day
    z-score is above `up_threshold`, SHORT if below `down_threshold`.
    """
    required = vol_window + 1 + pattern_days
    if len(closes) < required:
        return {"signal": "NONE", "reason": f"need at least {required} closes"}

    z = rolling_z_scores(closes, vol_window)
    window = z[-pattern_days:]
    if any(v is None for v in window):
        return {"signal": "NONE", "reason": "zero volatility in pattern window"}

    pattern = tuple(bucket(v) for v in window)
    match = lookup_pattern(bank, pattern, min_matches)
    if match["count"] < min_matches:
        return {"pattern": pattern, "signal": "NONE", "reason": "no historical bucket with enough matches"}

    forecast_z = match["mean_outcome_z"]
    if forecast_z > up_threshold:
        signal = "BUY"
    elif forecast_z < down_threshold:
        signal = "SHORT"
    else:
        signal = "NONE"

    return {
        "pattern": pattern, "matched_pattern": match["matched_pattern"],
        "matched_exactly": match["matched_exactly"], "distance": match["distance"],
        "match_count": match["count"], "forecast_z": forecast_z,
        "forecast_return": match["mean_outcome_return"], "signal": signal,
    }
