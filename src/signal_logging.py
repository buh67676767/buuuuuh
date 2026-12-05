"""Logging for the Gap Rebound and Whipsaw Fade strategies (STRATEGY_SPEC.md section 7).

For every signal that actually fires: date, strategy, ticker, the input
prices used, computed gap/vol/z values, signal, intended entry price, fill
price, exit price, position size, and gross/net P&L -- written as JSONL for
later analysis, and echoed to a human-readable text log. Days/stocks with no
signal aren't logged individually; `log_daily_summary` covers those.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LOG_DIR = Path(__file__).resolve().parent.parent / "data" / "logs"

_LOGGER = logging.getLogger("signal_strategies")
_configured = False


def _configure() -> None:
    global _configured
    if _configured:
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(LOG_DIR / "signal_strategies.log", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    _LOGGER.addHandler(file_handler)
    _LOGGER.addHandler(stream_handler)
    _LOGGER.setLevel(logging.INFO)
    _configured = True


def _write_jsonl(filename: str, record: dict[str, Any]) -> None:
    _configure()
    record = {"logged_at": datetime.now(UTC).isoformat(), **record}
    with open(LOG_DIR / filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def log_trade(strategy: str, record: dict[str, Any], dry_run: bool = False) -> None:
    """A signal that fired (BUY/SHORT), whether or not it was actually simulated."""
    _configure()
    tag = "DRY-RUN" if dry_run else "TRADE"
    _write_jsonl(f"{strategy}_signals.jsonl", {"dry_run": dry_run, **record})
    _LOGGER.info(
        "[%s][%s] %s %s z=%s entry=%s exit=%s net_pnl=%s",
        strategy, tag, record.get("ticker"), record.get("signal"),
        record.get("z") or record.get("z_gap") or record.get("z_today"),
        record.get("entry_price"), record.get("exit_price"), record.get("net_pnl"),
    )


def log_skip(strategy: str, date: Any, ticker: str, reason: str) -> None:
    """A stock not traded on a given day. Not required to be logged per the
    spec, but kept at debug level so data problems (e.g. many "missing data"
    skips in a row) are easy to find without cluttering the info-level log."""
    _configure()
    _LOGGER.debug("[%s] %s %s skipped: %s", strategy, date, ticker, reason)


def log_daily_summary(strategy: str, record: dict[str, Any]) -> None:
    """One line per day: stocks checked, signals, trades placed, skip reasons."""
    _write_jsonl(f"{strategy}_daily_summary.jsonl", record)
    _LOGGER.info(
        "[%s] %s summary: checked=%s signals=%s trades=%s skips=%s",
        strategy, record.get("date"), record.get("checked"),
        record.get("signals"), record.get("trades"), record.get("skip_reasons"),
    )
