"""Signal math for the Gap Rebound and Whipsaw Fade strategies.

Faithful translation of the verified reference implementation
(`reference_signals.py` from the strategy handoff package), generalized so
`vol_window` and the thresholds are parameters instead of module constants.
With the defaults (vol_window=20, gap z_threshold=-1.0, down_threshold=-1.0,
up_threshold=1.0) this reproduces the reference implementation's numbers
exactly -- see tests/test_signal_math.py, which runs it against every case
in tests/data/strategy_test_cases.json.

All prices must be split- and dividend-adjusted daily closes, oldest first.
"""

from __future__ import annotations

from collections.abc import Sequence
from statistics import stdev

DEFAULT_VOL_WINDOW = 20
DEFAULT_GAP_Z_THRESHOLD = -1.0
DEFAULT_DOWN_THRESHOLD = -1.0
DEFAULT_UP_THRESHOLD = 1.0


def daily_returns(closes: Sequence[float]) -> list[float]:
    """Close-to-close returns: closes[i] / closes[i-1] - 1."""
    return [closes[i] / closes[i - 1] - 1 for i in range(1, len(closes))]


def rolling_z_scores(closes: Sequence[float], vol_window: int = DEFAULT_VOL_WINDOW) -> list[float | None]:
    """Per-day z-score for every day in `closes`: z[i] = r[i] / vol[i-1], where
    r[i] is day i's close-to-close return and vol[i-1] is the sample std of
    the `vol_window` returns ending the day BEFORE i. This is the same
    formula whipsaw_fade_signal applies to just its last two days, applied
    here to every day in the series.

    Returns a list the same length as `closes`; entries are None where there
    isn't `vol_window` days of prior return history yet, or volatility is zero.
    """
    returns = daily_returns(closes)
    z: list[float | None] = [None] * len(closes)
    for i in range(vol_window + 1, len(closes)):
        window = returns[i - vol_window - 1 : i - 1]  # vol_window returns ending the day before i
        vol = stdev(window)
        if vol > 0:
            z[i] = returns[i - 1] / vol  # returns[i-1] is day i's own return
    return z


def gap_rebound_signal(
    closes: Sequence[float],
    today_open: float,
    vol_window: int = DEFAULT_VOL_WINDOW,
    z_threshold: float = DEFAULT_GAP_Z_THRESHOLD,
) -> dict:
    """GAP REBOUND (buy at the open, sell at the close of the same day).

    closes: the last `vol_window + 1` daily closes, oldest first, the last
        one being YESTERDAY's close.
    today_open: today's official opening price.

    Returns a dict with gap, vol, z_gap and signal ("BUY" or "NONE"), or
    signal "NONE" with a "reason" if there isn't enough history or volatility
    is zero.
    """
    if len(closes) < vol_window + 1:
        return {"signal": "NONE", "reason": f"need at least {vol_window + 1} closes"}
    closes = closes[-(vol_window + 1):]
    vol = stdev(daily_returns(closes))  # sample std of the `vol_window` returns ending yesterday
    gap = today_open / closes[-1] - 1
    if vol <= 0:
        return {"signal": "NONE", "reason": "zero volatility"}
    z_gap = gap / vol
    return {
        "gap": gap,
        "vol": vol,
        "z_gap": z_gap,
        "signal": "BUY" if z_gap < z_threshold else "NONE",
    }


def whipsaw_fade_signal(
    closes: Sequence[float],
    vol_window: int = DEFAULT_VOL_WINDOW,
    down_threshold: float = DEFAULT_DOWN_THRESHOLD,
    up_threshold: float = DEFAULT_UP_THRESHOLD,
) -> dict:
    """WHIPSAW FADE (short just before today's close, buy back at tomorrow's close).

    closes: the last `vol_window + 3` daily closes, oldest first. The last
        value is TODAY's close (or, live, the latest price a few minutes
        before the close).

    Signal is "SHORT" when yesterday was a big down day (z < down_threshold)
    and today is a big up day (z > up_threshold). Each day's z is its return
    divided by the volatility of the `vol_window` returns BEFORE it.
    """
    required = vol_window + 3
    if len(closes) < required:
        return {"signal": "NONE", "reason": f"need at least {required} closes"}
    r = daily_returns(closes[-required:])  # vol_window + 2 returns, the last is today's
    vol_before_today = stdev(r[-(vol_window + 1):-1])  # vol_window returns ending yesterday
    vol_before_yesterday = stdev(r[-(vol_window + 2):-2])  # vol_window returns ending the day before yesterday
    if vol_before_today <= 0 or vol_before_yesterday <= 0:
        return {"signal": "NONE", "reason": "zero volatility"}
    z_today = r[-1] / vol_before_today
    z_yesterday = r[-2] / vol_before_yesterday
    signal = "SHORT" if (z_yesterday < down_threshold and z_today > up_threshold) else "NONE"
    return {
        "return_yesterday": r[-2],
        "return_today": r[-1],
        "z_yesterday": z_yesterday,
        "z_today": z_today,
        "signal": signal,
    }
