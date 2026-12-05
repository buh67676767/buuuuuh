"""Automated live (paper, by default) trading for `Colossus` on Alpaca.

Unlike `Juggernaut` (constant leverage, nothing to compute), `Colossus`'s
target leverage changes over time: it starts at `base_leverage` and
ratchets permanently upward as its own smoothed cumulative gain crosses
`step_gain` thresholds, capped at `max_leverage` (see
`src/strategies.py::Colossus`). That "cumulative gain since the start" has
to be measured from *somewhere* -- in a backtest it's the first bar of the
trial; for a live account that runs indefinitely, this module anchors it to
the day live trading began for this symbol, persisted in
`data/colossus_live_state.json`. Every run re-fetches price history from
that anchor date through today, replays `Colossus.generate_signals` over
it (exactly reproducing the backtest's logic, just with "the trial" being
"since this account started"), and takes the last value as today's target
leverage -- then checks the account once and places at most one
rebalancing order if the current position has drifted more than
`rebalance_band` of equity from `leverage * equity`. Run it on a schedule
(Windows Task Scheduler; see README) once a trading day -- the same cadence
the strategy was designed and backtested at (daily bars). See
docs/live_trading.md for the full setup guide, including how to reset the
ratchet's anchor date.

Safety: `get_trading_client` defaults to Alpaca's PAPER endpoint
(`paper=True`). Pointing this at a real (live) account requires passing
`paper=False` *and* setting `ALPACA_CONFIRM_LIVE=yes-i-understand` in the
environment -- two separate, deliberate opt-ins, so a live account can never
be targeted by a single mistaken flag.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from alpaca.common.exceptions import APIError
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from .data import load_ohlcv
from .strategies import Colossus

STATE_PATH = Path(__file__).resolve().parent.parent / "data" / "colossus_live_state.json"


@dataclass
class LiveTradingConfig:
    symbol: str = "SPY"
    base_leverage: float = 1.5
    step_gain: float = 0.10
    step: float = 0.2
    max_leverage: float = 2.0
    smooth_window: int = 10
    rebalance_band: float = 0.05  # skip rebalancing while drift is under 5% of equity
    paper: bool = True


def load_or_init_entry_date(symbol: str, state_path: Path = STATE_PATH) -> str:
    """The date Colossus's ratchet should treat as "the start of the
    trial" for `symbol` -- the first time this was ever called for that
    symbol, persisted from then on so every later call measures cumulative
    gain from the same fixed point (matching how a backtest trial's start
    never moves). Delete the symbol's entry (or the whole file) to reset
    the ratchet back to base_leverage, anchored at the next run's date."""
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if symbol in state:
        return state[symbol]
    entry_date = date.today().isoformat()
    state[symbol] = entry_date
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2))
    return entry_date


def compute_target_leverage(config: LiveTradingConfig, entry_date: str) -> float:
    """Fetch price history from `entry_date` through today and replay
    `Colossus.generate_signals` over it -- the last value is today's target
    leverage. Fetched fresh (no cache reuse) since the end date moves every
    day, unlike the backtest's fixed historical windows."""
    end_date = (date.today() + timedelta(days=1)).isoformat()
    df = load_ohlcv(config.symbol, entry_date, end_date, use_cache=False)
    strategy = Colossus(
        base_leverage=config.base_leverage,
        step_gain=config.step_gain,
        step=config.step,
        max_leverage=config.max_leverage,
        smooth_window=config.smooth_window,
    )
    return float(strategy.generate_signals(df).iloc[-1])


def get_trading_client(config: LiveTradingConfig) -> TradingClient:
    """Build an Alpaca `TradingClient` from `ALPACA_API_KEY` /
    `ALPACA_SECRET_KEY` in the environment (see `.env.example`)."""
    api_key = os.environ.get("ALPACA_API_KEY")
    secret_key = os.environ.get("ALPACA_SECRET_KEY")
    if not api_key or not secret_key:
        raise RuntimeError(
            "ALPACA_API_KEY / ALPACA_SECRET_KEY not set -- copy .env.example to "
            ".env and fill in your Alpaca PAPER account's keys."
        )
    if not config.paper and os.environ.get("ALPACA_CONFIRM_LIVE") != "yes-i-understand":
        raise RuntimeError(
            "Refusing to trade a LIVE account: config.paper=False but "
            "ALPACA_CONFIRM_LIVE=yes-i-understand is not set in the environment."
        )
    return TradingClient(api_key, secret_key, paper=config.paper)


def current_position_value(client: TradingClient, symbol: str) -> float:
    """Dollar market value currently held in `symbol`, or 0.0 if flat."""
    try:
        position = client.get_open_position(symbol)
    except APIError:
        return 0.0
    return float(position.market_value)


def compute_rebalance_order(
    equity: float,
    current_value: float,
    symbol: str,
    leverage: float,
    rebalance_band: float,
) -> MarketOrderRequest | None:
    """Pure sizing logic (no network calls) -- the same target as the
    backtest engine's `_simulate`: `target = leverage * equity`, expressed in
    dollars rather than shares since Alpaca's notional orders handle
    fractional sizing directly. Returns `None` if the drift is under
    `rebalance_band` of equity (skips a trade too small to matter),
    otherwise a notional market order for the difference.
    """
    if equity <= 0:
        return None
    target_value = leverage * equity
    delta = target_value - current_value
    if abs(delta) / equity < rebalance_band:
        return None
    side = OrderSide.BUY if delta > 0 else OrderSide.SELL
    return MarketOrderRequest(
        symbol=symbol,
        notional=round(abs(delta), 2),
        side=side,
        time_in_force=TimeInForce.DAY,
    )


def run_rebalance(config: LiveTradingConfig, dry_run: bool = False) -> dict:
    """Check the account once and place at most one rebalancing order.
    Returns a summary dict for logging; does nothing (and says so) if the
    market is closed or the position is already within `rebalance_band`."""
    client = get_trading_client(config)

    clock = client.get_clock()
    if not clock.is_open:
        return {"action": "skipped", "reason": "market is closed", "next_open": str(clock.next_open)}

    entry_date = load_or_init_entry_date(config.symbol)
    leverage = compute_target_leverage(config, entry_date)

    account = client.get_account()
    equity = float(account.equity)
    current_value = current_position_value(client, config.symbol)

    order_request = compute_rebalance_order(
        equity, current_value, config.symbol, leverage, config.rebalance_band
    )
    if order_request is None:
        return {
            "action": "skipped",
            "reason": "within rebalance band",
            "entry_date": entry_date,
            "leverage": leverage,
            "equity": equity,
            "current_value": current_value,
            "target_value": leverage * equity,
        }

    summary = {
        "action": "would_submit" if dry_run else "submitted",
        "symbol": order_request.symbol,
        "side": order_request.side.value,
        "notional": order_request.notional,
        "entry_date": entry_date,
        "leverage": leverage,
        "equity": equity,
        "current_value": current_value,
        "target_value": leverage * equity,
    }
    if not dry_run:
        order = client.submit_order(order_request)
        summary["order_id"] = str(order.id)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebalance one Alpaca account to Colossus's target leverage.")
    parser.add_argument("--symbol", default="SPY", help="Ticker to hold (default: SPY).")
    parser.add_argument("--base-leverage", type=float, default=1.5, help="Floor leverage, never gone below (default: 1.5).")
    parser.add_argument("--step-gain", type=float, default=0.10, help="Cumulative gain fraction that unlocks one more ratchet step (default: 0.10).")
    parser.add_argument("--step", type=float, default=0.2, help="Leverage added per unlocked ratchet step (default: 0.2).")
    parser.add_argument("--max-leverage", type=float, default=2.0, help="Ratchet cap (default: 2.0).")
    parser.add_argument("--smooth-window", type=int, default=10, help="Rolling-mean window (days) the ratchet tracks (default: 10).")
    parser.add_argument(
        "--rebalance-band", type=float, default=0.05,
        help="Skip rebalancing while drift is under this fraction of equity (default: 0.05).",
    )
    parser.add_argument(
        "--live", action="store_true",
        help="Trade the REAL account instead of paper. Also requires ALPACA_CONFIRM_LIVE=yes-i-understand in the environment.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Compute and print the order without submitting it.")
    return parser.parse_args()


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    args = _parse_args()
    cfg = LiveTradingConfig(
        symbol=args.symbol,
        base_leverage=args.base_leverage,
        step_gain=args.step_gain,
        step=args.step,
        max_leverage=args.max_leverage,
        smooth_window=args.smooth_window,
        rebalance_band=args.rebalance_band,
        paper=not args.live,
    )
    result = run_rebalance(cfg, dry_run=args.dry_run)
    print(result)
