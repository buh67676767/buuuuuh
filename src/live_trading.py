"""Automated live (paper, by default) trading for `Juggernaut` on Alpaca.

Juggernaut has no entry/exit logic -- its target is always `leverage *
equity` held in one symbol (see `src/strategies.py::Juggernaut`). There is
nothing to run continuously: this module checks the account once, compares
the current position's dollar value to that target, and places at most one
rebalancing order if it has drifted more than `rebalance_band` of equity.
Run it on a schedule (Windows Task Scheduler; see README) once a trading
day -- the same cadence the strategy was designed and backtested at (daily
bars). See docs/live_trading.md for the full setup guide.

Safety: `get_trading_client` defaults to Alpaca's PAPER endpoint
(`paper=True`). Pointing this at a real (live) account requires passing
`paper=False` *and* setting `ALPACA_CONFIRM_LIVE=yes-i-understand` in the
environment -- two separate, deliberate opt-ins, so a live account can never
be targeted by a single mistaken flag.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

from alpaca.common.exceptions import APIError
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest


@dataclass
class LiveTradingConfig:
    symbol: str = "SPY"
    leverage: float = 1.5
    rebalance_band: float = 0.05  # skip rebalancing while drift is under 5% of equity
    paper: bool = True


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

    account = client.get_account()
    equity = float(account.equity)
    current_value = current_position_value(client, config.symbol)

    order_request = compute_rebalance_order(
        equity, current_value, config.symbol, config.leverage, config.rebalance_band
    )
    if order_request is None:
        return {
            "action": "skipped",
            "reason": "within rebalance band",
            "equity": equity,
            "current_value": current_value,
            "target_value": config.leverage * equity,
        }

    summary = {
        "action": "would_submit" if dry_run else "submitted",
        "symbol": order_request.symbol,
        "side": order_request.side.value,
        "notional": order_request.notional,
        "equity": equity,
        "current_value": current_value,
        "target_value": config.leverage * equity,
    }
    if not dry_run:
        order = client.submit_order(order_request)
        summary["order_id"] = str(order.id)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebalance one Alpaca account to Juggernaut's target leverage.")
    parser.add_argument("--symbol", default="SPY", help="Ticker to hold (default: SPY).")
    parser.add_argument("--leverage", type=float, default=1.5, help="Target leverage multiple (default: 1.5).")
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
        symbol=args.symbol, leverage=args.leverage, rebalance_band=args.rebalance_band, paper=not args.live
    )
    result = run_rebalance(cfg, dry_run=args.dry_run)
    print(result)
