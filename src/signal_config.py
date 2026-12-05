"""Configuration for the Gap Rebound and Whipsaw Fade signal strategies.

Every setting in STRATEGY_SPEC.md section 5 is represented here with its
spec default, loaded from (and overridable in) `config/settings.yaml` under
the `signal_strategies:` key. Nothing here is hardcoded in the strategy code
itself -- `load_signal_strategies_config()` is the single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

SETTINGS_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"

# Approximate Nasdaq-100 membership (snapshot). Any list of US tickers works --
# update this list (or override `universe` in settings.yaml) as membership changes.
DEFAULT_UNIVERSE: list[str] = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "AVGO", "TSLA", "COST",
    "NFLX", "AMD", "PEP", "ADBE", "CSCO", "TMUS", "INTC", "QCOM", "CMCSA", "TXN",
    "AMGN", "HON", "INTU", "AMAT", "BKNG", "ISRG", "VRTX", "SBUX", "ADP", "GILD",
    "MDLZ", "REGN", "PANW", "ADI", "LRCX", "PYPL", "MU", "SNPS", "CDNS", "KLAC",
    "MELI", "ASML", "CSX", "MAR", "ORLY", "CTAS", "PCAR", "CRWD", "ABNB", "FTNT",
    "MNST", "NXPI", "ROP", "PAYX", "AEP", "ODFL", "DXCM", "KDP", "EXC", "CPRT",
    "FAST", "EA", "VRSK", "GEHC", "IDXX", "XEL", "CHTR", "DDOG", "CCEP", "TTD",
    "TEAM", "ANSS", "ZS", "BIIB", "ON", "MRVL", "WBD", "ILMN", "LULU", "MDB",
    "KHC", "WDAY", "CTSH", "CSGP", "DLTR", "SIRI", "ENPH", "GFS", "ROST", "BKR",
    "FANG", "DASH", "TTWO", "CDW", "APP", "ARM", "AXON", "PLTR", "LIN", "SMCI",
]


@dataclass
class GapReboundConfig:
    enabled: bool = True
    capital: float = 10_000.0  # spec: "set by user" -- this is a placeholder default
    z_threshold: float = -1.0  # buy if z_gap below this


@dataclass
class WhipsawFadeConfig:
    enabled: bool = True
    capital: float = 10_000.0  # spec: "set by user" -- this is a placeholder default
    down_threshold: float = -1.0  # yesterday's z must be below this
    up_threshold: float = 1.0  # today's z must be above this
    decision_time_et: str = "15:50"  # informational; see docs/signal_strategies.md


DEFAULT_PATTERN_BANK_PATH = "data/pattern_bank/nasdaq100_2010_2020_3day_bank.csv"


@dataclass
class PatternMatchConfig:
    enabled: bool = False  # off by default: requires a prebuilt bank (see src/build_pattern_bank.py)
    capital: float = 10_000.0
    pattern_days: int = 3  # days of history that form a pattern
    up_threshold: float = 0.1  # buy if the matched bucket's avg next-day z is above this
    down_threshold: float = -0.1  # short if the matched bucket's avg next-day z is below this
    min_matches: int = 30  # a bucket needs at least this many historical cases to be trusted
    bank_path: str = DEFAULT_PATTERN_BANK_PATH


@dataclass
class SignalStrategiesConfig:
    universe: list[str] = field(default_factory=lambda: list(DEFAULT_UNIVERSE))
    gap_rebound: GapReboundConfig = field(default_factory=GapReboundConfig)
    whipsaw_fade: WhipsawFadeConfig = field(default_factory=WhipsawFadeConfig)
    pattern_match: PatternMatchConfig = field(default_factory=PatternMatchConfig)
    vol_window: int = 20  # returns used for volatility
    max_position_fraction: float = 0.25  # 1.0 = backtest behaviour (no cap)
    transaction_cost_pct_round_trip: float = 0.001  # matches the backtest's cost assumption


def load_signal_strategies_config(path: Path | None = None) -> SignalStrategiesConfig:
    """Load the `signal_strategies:` section of config/settings.yaml, falling
    back to spec defaults for anything missing or if the file/section doesn't
    exist yet."""
    path = path or SETTINGS_PATH
    raw: dict = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        raw = data.get("signal_strategies", {}) or {}

    gap_raw = raw.get("gap_rebound", {}) or {}
    whip_raw = raw.get("whipsaw_fade", {}) or {}
    pattern_raw = raw.get("pattern_match", {}) or {}

    return SignalStrategiesConfig(
        universe=list(raw.get("universe") or DEFAULT_UNIVERSE),
        gap_rebound=GapReboundConfig(
            enabled=bool(gap_raw.get("enabled", True)),
            capital=float(gap_raw.get("capital", 10_000.0)),
            z_threshold=float(gap_raw.get("z_threshold", -1.0)),
        ),
        whipsaw_fade=WhipsawFadeConfig(
            enabled=bool(whip_raw.get("enabled", True)),
            capital=float(whip_raw.get("capital", 10_000.0)),
            down_threshold=float(whip_raw.get("down_threshold", -1.0)),
            up_threshold=float(whip_raw.get("up_threshold", 1.0)),
            decision_time_et=str(whip_raw.get("decision_time_et", "15:50")),
        ),
        pattern_match=PatternMatchConfig(
            enabled=bool(pattern_raw.get("enabled", False)),
            capital=float(pattern_raw.get("capital", 10_000.0)),
            pattern_days=int(pattern_raw.get("pattern_days", 3)),
            up_threshold=float(pattern_raw.get("up_threshold", 0.1)),
            down_threshold=float(pattern_raw.get("down_threshold", -0.1)),
            min_matches=int(pattern_raw.get("min_matches", 30)),
            bank_path=str(pattern_raw.get("bank_path", DEFAULT_PATTERN_BANK_PATH)),
        ),
        vol_window=int(raw.get("vol_window", 20)),
        max_position_fraction=float(raw.get("max_position_fraction", 0.25)),
        transaction_cost_pct_round_trip=float(raw.get("transaction_cost_pct_round_trip", 0.001)),
    )
