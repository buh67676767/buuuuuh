"""Trading Lab -- interactive strategy backtesting.

Run with: streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src import llm, strategy_store
from src.data import load_ohlcv
from src.engine import run_backtest, run_periodic_backtest
from src.metrics import (
    cumulative_period_pnls,
    metrics_table,
    periodic_summary,
    periodic_table,
    rolling_window_table,
    total_pnl,
)
from src.pattern_bank import load_pattern_bank
from src.pattern_strategy import run_pattern_strategy_backtest
from src.signal_backtest import run_gap_rebound_backtest, run_whipsaw_fade_backtest
from src.signal_config import load_signal_strategies_config
from src.spec_strategy import SpecStrategy, StrategySpec
from src.strategies import STRATEGY_REGISTRY

load_dotenv()

st.set_page_config(page_title="Trading Lab", layout="wide")

# Fixed categorical order -- see dataviz skill: never cycle hues, assign by entity.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

BAR_WIDTH_PX = 110
MAX_CHART_WIDTH_PX = 900


def bar_chart_width(n_bars: int) -> int:
    """Each bar gets a fixed footprint up to a cap; past that the bars shrink
    to fit instead of the chart (or an individual bar) overflowing the screen."""
    return min(MAX_CHART_WIDTH_PX, max(BAR_WIDTH_PX * n_bars + 150, 300))


def render_market_data(df: pd.DataFrame, ticker: str) -> None:
    """Raw OHLC price chart for the ticker actually fed into the backtest --
    gives the strategy results something to be read against (was the market
    trending, flat, crashing?) that a return/equity number alone can't show."""
    st.subheader("Market data")
    st.caption(f"Raw {ticker} price over the backtested range -- for context, not part of any strategy's results.")
    price_fig = go.Figure(
        go.Candlestick(
            x=df.index,
            open=df["open"], high=df["high"], low=df["low"], close=df["close"],
            name=ticker,
            increasing_line_color=PALETTE[2], decreasing_line_color=PALETTE[7],
        )
    )
    price_fig.update_layout(
        xaxis_title="Date", yaxis_title="Price ($)", height=400,
        xaxis_rangeslider_visible=False,
    )
    st.plotly_chart(price_fig, use_container_width=True)


TICKER_PRESETS = {
    "Stocks / ETFs": ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "SPY", "QQQ", "VTI"],
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD"],
    "Commodities": ["GC=F (Gold)", "SI=F (Silver)", "CL=F (Crude Oil)", "NG=F (Natural Gas)", "HG=F (Copper)"],
}

BUILTIN_DESCRIPTIONS = {
    "buy_and_hold": (
        "Buys at the start and holds for the whole period. The baseline every other "
        "strategy should beat -- if a strategy can't outperform this, its added "
        "complexity and trading costs aren't paying for themselves."
    ),
    "sma_cross": (
        "Trend-following. Goes long when the fast moving average rises above the slow "
        "one (a sign an uptrend is taking hold) and exits when it crosses back below. "
        "Aims to ride sustained trends and sit out choppy, directionless periods."
    ),
    "rsi_mean_reversion": (
        "Mean-reversion. Buys when RSI shows the price has dropped sharply (oversold), "
        "betting on a bounce back toward the average, and exits once momentum has "
        "recovered."
    ),
    "bollinger_breakout": (
        "Volatility breakout. Buys when price pushes above its upper Bollinger Band -- "
        "a statistically unusual move suggesting strong momentum -- and exits once "
        "price falls back toward the average."
    ),
    "bollinger_breakout_short": (
        "Volatility breakout, both directions. Same long entry as bollinger_breakout, "
        "plus shorts when price pushes below the lower Bollinger Band -- a large drop, "
        "not just a dip -- betting the move continues. Exits either side once price "
        "reverts to the average."
    ),
    "juggernaut": (
        "The lab's magnum opus. Constant leverage, always long -- no trend filter, no "
        "vol targeting, no entry/exit logic at all. Found to beat buy_and_hold's total "
        "return on ~9 out of 10 independent (ticker, time-window) trials; every "
        "risk-managed alternative tried scored worse on that metric. Real trade-off: it "
        "loses by *more* than buy_and_hold on the trials it does lose, since leverage "
        "cuts both ways. See docs/win_rate_research.md before raising leverage past 1.5-2x."
    ),
}

BUILTIN_PARAMS = {
    "buy_and_hold": {},
    "sma_cross": {
        "fast": {"min": 5, "max": 100, "default": 20},
        "slow": {"min": 10, "max": 300, "default": 50},
    },
    "rsi_mean_reversion": {
        "period": {"min": 5, "max": 50, "default": 14},
        "oversold": {"min": 10, "max": 45, "default": 30},
        "exit_level": {"min": 40, "max": 70, "default": 50},
    },
    "bollinger_breakout": {
        "period": {"min": 5, "max": 100, "default": 20},
        "num_std": {"min": 0.5, "max": 4.0, "default": 2.0, "step": 0.1},
    },
    "bollinger_breakout_short": {
        "period": {"min": 5, "max": 100, "default": 20},
        "num_std": {"min": 0.5, "max": 4.0, "default": 2.0, "step": 0.1},
    },
    "juggernaut": {
        "leverage": {"min": 1.0, "max": 3.0, "default": 1.5, "step": 0.1},
    },
}

SIGNAL_STRATEGY_DESCRIPTIONS = {
    "gap_rebound": (
        "Buys when a stock opens far below yesterday's close (z_gap below threshold) "
        "and sells the same day at the close, betting the drop partly recovers intraday. "
        "Portfolio-level (own universe, run separately in Run & Compare), paper-trading only "
        "-- failed its out-of-sample backtest; see docs/signal_strategies.md. Never connect "
        "to a real-money account."
    ),
    "whipsaw_fade": (
        "Shorts a stock when a big up day follows a big down day (z thresholds), betting "
        "the reversal partly fades, and covers at the next trading day's close. "
        "Portfolio-level (own universe, run separately in Run & Compare), paper-trading only "
        "-- failed its out-of-sample backtest; see docs/signal_strategies.md. Never connect "
        "to a real-money account."
    ),
    "pattern_match": (
        "Looks up a stock's last 3 days of (volatility-normalized) performance in a "
        "historical bank of how similar patterns, across any Nasdaq-100 stock, performed "
        "the next day; buys or shorts today at the open if the average historical outcome "
        "is strong enough, and exits at today's close. Requires a prebuilt bank -- see "
        "docs/signal_strategies.md."
    ),
}

RISK_WINDOWS = {
    "~1 month (21d)": 21,
    "~3 months (63d)": 63,
    "~6 months (126d)": 126,
    "~1 year (252d)": 252,
}

REPEAT_PERIODS = {
    "None -- run once over the full range": None,
    "Day": "day",
    "Week": "week",
    "Fortnight": "fortnight",
    "Month": "month",
    "Year": "year",
}


def init_state() -> None:
    defaults = {
        "api_key": "",
        "generated_spec": None,
        "suggested_ideas": [],
        "results": None,
        "results_meta": None,
        "results_mode": None,
        "periodic_results": None,
        "signal_results": {},
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def render_spec_card(spec: StrategySpec) -> None:
    st.markdown(f"**{spec.name}**")
    st.write(spec.description)
    if spec.indicators:
        st.caption("Indicators: " + ", ".join(f"`{i.id}` ({i.type})" for i in spec.indicators))

    def fmt_rule(rule_set):
        if rule_set is None:
            return "—"
        parts = []
        for c in rule_set.conditions:
            rhs = c.right_indicator if c.right_indicator is not None else c.right_value
            parts.append(f"{c.left} {c.operator} {rhs}")
        return " AND ".join(parts)

    st.write(f"Entry long: `{fmt_rule(spec.entry_long)}`")
    st.write(f"Exit long: `{fmt_rule(spec.exit_long)}`")
    if spec.allow_short:
        st.write(f"Entry short: `{fmt_rule(spec.entry_short)}`")
        st.write(f"Exit short: `{fmt_rule(spec.exit_short)}`")
    with st.expander("Raw spec (JSON)"):
        st.json(spec.model_dump())


init_state()

st.title("Trading Lab")
st.caption(
    "Describe strategies in plain English, or ask for ideas. Test them against real "
    "historical data with a no-lookahead backtest engine, and compare profit/loss and risk."
)

with st.sidebar:
    st.header("Market")
    asset_class = st.selectbox("Asset class", list(TICKER_PRESETS.keys()))
    preset = st.selectbox("Ticker", TICKER_PRESETS[asset_class] + ["Custom..."])
    if preset == "Custom...":
        ticker = st.text_input("Custom ticker (Yahoo Finance symbol)", value="AAPL").strip().upper()
    else:
        ticker = preset.split(" ")[0]

    st.header("Timeframe")
    c1, c2 = st.columns(2)
    start_date = c1.date_input("Start", value=(pd.Timestamp.today() - pd.DateOffset(years=5)).date())
    end_date = c2.date_input("End", value=pd.Timestamp.today().date())
    interval = "1d"

    st.header("Backtest settings")
    initial_cash = st.number_input("Initial cash ($)", min_value=100.0, value=10_000.0, step=1_000.0)
    commission_pct = st.number_input("Commission (%)", min_value=0.0, value=0.1, step=0.05) / 100
    slippage_pct = st.number_input("Slippage (%)", min_value=0.0, value=0.05, step=0.05) / 100

    st.header("Claude API key")
    st.session_state.api_key = st.text_input(
        "Anthropic API key",
        value=st.session_state.api_key,
        type="password",
        help=(
            "Used only in this session to call Claude for 'Describe a Strategy' and "
            "'Suggest Ideas'. Not written to disk. Alternatively, set ANTHROPIC_API_KEY "
            "in this project's .env file."
        ),
    )

tab_library, tab_describe, tab_suggest, tab_run = st.tabs(
    ["Strategy Library", "Describe a Strategy", "Suggest Ideas", "Run & Compare"]
)

with tab_library:
    st.subheader("Built-in strategies")
    for name in STRATEGY_REGISTRY:
        with st.expander(name, expanded=(name == "buy_and_hold")):
            st.caption(BUILTIN_DESCRIPTIONS.get(name, ""))
            st.checkbox("Include in next run", value=(name == "buy_and_hold"), key=f"chk_{name}")
            for param, cfg in BUILTIN_PARAMS.get(name, {}).items():
                if isinstance(cfg["default"], float):
                    st.number_input(
                        param,
                        min_value=float(cfg["min"]),
                        max_value=float(cfg["max"]),
                        value=float(cfg["default"]),
                        step=float(cfg.get("step", 0.1)),
                        key=f"param_{name}_{param}",
                    )
                else:
                    st.number_input(
                        param,
                        min_value=int(cfg["min"]),
                        max_value=int(cfg["max"]),
                        value=int(cfg["default"]),
                        step=1,
                        key=f"param_{name}_{param}",
                    )

    signal_config = load_signal_strategies_config()
    default_signal_universe = " ".join(TICKER_PRESETS["Stocks / ETFs"][:6])

    with st.expander("Gap Rebound"):
        st.caption(SIGNAL_STRATEGY_DESCRIPTIONS["gap_rebound"])
        st.checkbox(
            "Include in next run", value=signal_config.gap_rebound.enabled, key="chk_signal_gap_rebound"
        )
        st.number_input(
            "Capital ($)", min_value=100.0, value=float(signal_config.gap_rebound.capital), step=500.0,
            key="param_signal_gap_rebound_capital",
        )
        st.number_input(
            "z threshold (buy if z_gap below this)", value=float(signal_config.gap_rebound.z_threshold),
            step=0.1, key="param_signal_gap_rebound_z_threshold",
        )
        st.text_input(
            "Universe (space-separated tickers)", value=default_signal_universe, key="universe_gap_rebound",
            help=(
                "The strategy was developed on Nasdaq-100 stocks; this is a small, fast "
                "demo subset. The full default universe is in config/settings.yaml."
            ),
        )

    with st.expander("Whipsaw Fade"):
        st.caption(SIGNAL_STRATEGY_DESCRIPTIONS["whipsaw_fade"])
        st.checkbox(
            "Include in next run", value=signal_config.whipsaw_fade.enabled, key="chk_signal_whipsaw_fade"
        )
        st.number_input(
            "Capital ($)", min_value=100.0, value=float(signal_config.whipsaw_fade.capital), step=500.0,
            key="param_signal_whipsaw_fade_capital",
        )
        st.number_input(
            "Down threshold (yesterday's z must be below this)",
            value=float(signal_config.whipsaw_fade.down_threshold), step=0.1,
            key="param_signal_whipsaw_fade_down_threshold",
        )
        st.number_input(
            "Up threshold (today's z must be above this)",
            value=float(signal_config.whipsaw_fade.up_threshold), step=0.1,
            key="param_signal_whipsaw_fade_up_threshold",
        )
        st.text_input(
            "Universe (space-separated tickers)", value=default_signal_universe, key="universe_whipsaw_fade",
            help=(
                "The strategy was developed on Nasdaq-100 stocks; this is a small, fast "
                "demo subset. The full default universe is in config/settings.yaml."
            ),
        )

    st.subheader("Your saved strategies")
    saved = strategy_store.load_specs()
    if not saved:
        st.caption("None yet -- describe one or ask for ideas in the other tabs.")
    for slug, spec in saved:
        with st.expander(spec.name):
            st.checkbox("Include in next run", value=True, key=f"chk_custom_{slug}")
            render_spec_card(spec)
            if st.button("Delete", key=f"delete_{slug}"):
                strategy_store.delete_spec(slug)
                st.rerun()

    st.subheader("Pattern Match (experimental -- needs a prebuilt bank)")
    st.caption(
        "Portfolio-level, same timing model as Gap Rebound/Whipsaw Fade above -- run "
        "separately in the Run & Compare tab. Thresholds are untuned defaults; see "
        "docs/signal_strategies.md. Paper-trading only."
    )
    with st.expander("Pattern Match"):
        st.caption(SIGNAL_STRATEGY_DESCRIPTIONS["pattern_match"])
        bank_path = Path(signal_config.pattern_match.bank_path)
        if not bank_path.exists():
            st.warning(
                f"No pattern bank at `{bank_path}` yet. Build one first from a terminal: "
                "`python -m src.build_pattern_bank --start 2010-01-01 --end 2020-12-31` "
                "(takes a few minutes -- one download per ticker)."
            )
        else:
            bank_preview = load_pattern_bank(bank_path)
            covered = bank_preview[bank_preview["count"] >= signal_config.pattern_match.min_matches]
            st.caption(
                f"Bank: {len(bank_preview)} distinct patterns, {len(covered)} with >= "
                f"{signal_config.pattern_match.min_matches} matches. Average outcome z ranges "
                f"{bank_preview['mean_outcome_z'].min():.2f} to {bank_preview['mean_outcome_z'].max():.2f} "
                "across buckets -- use that to judge the thresholds below."
            )
        st.checkbox(
            "Include in next run", value=signal_config.pattern_match.enabled, key="chk_signal_pattern_match",
            disabled=not bank_path.exists(),
        )
        st.number_input(
            "Capital ($)", min_value=100.0, value=float(signal_config.pattern_match.capital), step=500.0,
            key="param_signal_pattern_match_capital",
        )
        st.number_input(
            "Up threshold (buy if matched bucket's avg next-day z is above this)",
            value=float(signal_config.pattern_match.up_threshold), step=0.05,
            key="param_signal_pattern_match_up_threshold",
        )
        st.number_input(
            "Down threshold (short if matched bucket's avg next-day z is below this)",
            value=float(signal_config.pattern_match.down_threshold), step=0.05,
            key="param_signal_pattern_match_down_threshold",
        )
        st.number_input(
            "Minimum matches (a bucket needs at least this many historical cases to be trusted)",
            min_value=1, value=int(signal_config.pattern_match.min_matches), step=5,
            key="param_signal_pattern_match_min_matches",
        )
        st.text_input(
            "Universe (space-separated tickers)", value=default_signal_universe, key="universe_pattern_match",
            help="The universe to backtest live; the bank itself was built from a separate (usually larger) universe.",
        )

    st.caption("`vol_window`, `max_position_fraction`, and transaction cost come from config/settings.yaml.")

with tab_describe:
    st.subheader("Describe a strategy in plain English")
    description = st.text_area(
        "Strategy idea",
        height=120,
        placeholder=(
            "e.g. Buy when the 50-day moving average crosses above the 200-day moving "
            "average, and sell when RSI goes above 75."
        ),
    )
    if st.button("Generate strategy", type="primary"):
        if not description.strip():
            st.warning("Describe a strategy idea first.")
        else:
            with st.spinner("Asking Claude to design the strategy..."):
                try:
                    st.session_state.generated_spec = llm.generate_strategy_from_description(
                        description, api_key=st.session_state.api_key or None
                    )
                except Exception as e:
                    st.error(f"Couldn't generate a strategy: {e}")

    if st.session_state.generated_spec:
        spec = st.session_state.generated_spec
        render_spec_card(spec)
        save_name = st.text_input("Save as", value=spec.name, key="save_name_describe")
        if st.button("Save to library", key="save_describe"):
            strategy_store.save_spec(spec.model_copy(update={"name": save_name}))
            st.success(f"Saved '{save_name}' to the library.")
            st.session_state.generated_spec = None
            st.rerun()

with tab_suggest:
    st.subheader("Get new strategy ideas from Claude")
    n_ideas = st.slider("How many ideas?", 1, 5, 3)
    context = st.text_input("Optional context (e.g. 'low-volatility ETFs', 'crypto momentum')", "")
    if st.button("Suggest ideas", type="primary"):
        with st.spinner("Asking Claude for ideas..."):
            try:
                st.session_state.suggested_ideas = llm.suggest_strategy_ideas(
                    n_ideas, context, api_key=st.session_state.api_key or None
                )
            except Exception as e:
                st.error(f"Couldn't get ideas: {e}")

    for idx, spec in enumerate(st.session_state.suggested_ideas):
        with st.container(border=True):
            render_spec_card(spec)
            if st.button("Save to library", key=f"save_idea_{idx}"):
                strategy_store.save_spec(spec)
                st.success(f"Saved '{spec.name}' to the library.")

with tab_run:
    st.subheader("Run backtest")
    repeat_label = st.selectbox(
        "Repeat every",
        list(REPEAT_PERIODS.keys()),
        index=0,
        help=(
            "'None' runs the strategy once, continuously, over the whole date range. "
            "Any other choice splits the range into back-to-back periods (e.g. every "
            "month) and re-runs the strategy fresh in each one, with cash and position "
            "reset at the start of each period -- good for testing a short-term / "
            "trading-style strategy rather than a buy-and-hold-style one."
        ),
    )
    period_key = REPEAT_PERIODS[repeat_label]

    if period_key is None:
        window_label = st.selectbox("Risk window (for the variance table)", list(RISK_WINDOWS.keys()), index=2)
        window_days = RISK_WINDOWS[window_label]
    else:
        st.caption(
            "Each period starts over with your initial cash and no open position -- "
            "periods are independent trials, not a single compounding run. Indicators "
            "still see full history, so there's no warm-up gap at the start of each period."
        )

    if st.button("Run backtest", type="primary"):
        strategies = []
        for name, factory in STRATEGY_REGISTRY.items():
            if st.session_state.get(f"chk_{name}"):
                kwargs = {
                    param: st.session_state.get(f"param_{name}_{param}")
                    for param in BUILTIN_PARAMS.get(name, {})
                }
                strategies.append(factory(**kwargs))

        for slug, spec in strategy_store.load_specs():
            if st.session_state.get(f"chk_custom_{slug}"):
                try:
                    strategies.append(SpecStrategy(spec))
                except Exception as e:
                    st.error(f"Skipping '{spec.name}': {e}")

        if not strategies:
            st.warning("Select at least one strategy in the Strategy Library tab.")
        elif not ticker:
            st.warning("Enter a ticker in the sidebar.")
        else:
            df = None
            try:
                with st.spinner(f"Loading {ticker} data..."):
                    df = load_ohlcv(ticker, str(start_date), str(end_date), interval)
            except Exception as e:
                st.error(f"Couldn't load data for {ticker}: {e}")

            if df is not None:
                st.session_state.market_df = df
                st.session_state.market_ticker = ticker

            if df is not None and period_key is None:
                results = [
                    run_backtest(
                        df, strat,
                        initial_cash=initial_cash,
                        commission_pct=commission_pct,
                        slippage_pct=slippage_pct,
                    )
                    for strat in strategies
                ]
                st.session_state.results = results
                st.session_state.results_mode = "single"
                st.session_state.results_meta = {
                    "ticker": ticker, "start": str(start_date), "end": str(end_date),
                    "interval": interval, "window_days": window_days,
                }
            elif df is not None:
                periodic = {
                    strat.name: run_periodic_backtest(
                        df, strat, period_key,
                        initial_cash=initial_cash,
                        commission_pct=commission_pct,
                        slippage_pct=slippage_pct,
                    )
                    for strat in strategies
                }
                st.session_state.periodic_results = periodic
                st.session_state.results_mode = "periodic"
                st.session_state.results_meta = {
                    "ticker": ticker, "start": str(start_date), "end": str(end_date),
                    "interval": interval, "period_label": repeat_label,
                }

        signal_results = {}
        if st.session_state.get("chk_signal_gap_rebound"):
            cfg = load_signal_strategies_config()
            cfg.gap_rebound.enabled = True
            cfg.gap_rebound.capital = st.session_state["param_signal_gap_rebound_capital"]
            cfg.gap_rebound.z_threshold = st.session_state["param_signal_gap_rebound_z_threshold"]
            universe = st.session_state.get("universe_gap_rebound", "").split() or None
            try:
                with st.spinner("Running Gap Rebound..."):
                    signal_results["gap_rebound"] = run_gap_rebound_backtest(
                        str(start_date), str(end_date), config=cfg, universe=universe
                    )
            except Exception as e:
                st.error(f"Gap Rebound failed: {e}")

        if st.session_state.get("chk_signal_whipsaw_fade"):
            cfg = load_signal_strategies_config()
            cfg.whipsaw_fade.enabled = True
            cfg.whipsaw_fade.capital = st.session_state["param_signal_whipsaw_fade_capital"]
            cfg.whipsaw_fade.down_threshold = st.session_state["param_signal_whipsaw_fade_down_threshold"]
            cfg.whipsaw_fade.up_threshold = st.session_state["param_signal_whipsaw_fade_up_threshold"]
            universe = st.session_state.get("universe_whipsaw_fade", "").split() or None
            try:
                with st.spinner("Running Whipsaw Fade..."):
                    signal_results["whipsaw_fade"] = run_whipsaw_fade_backtest(
                        str(start_date), str(end_date), config=cfg, universe=universe
                    )
            except Exception as e:
                st.error(f"Whipsaw Fade failed: {e}")

        if st.session_state.get("chk_signal_pattern_match"):
            cfg = load_signal_strategies_config()
            cfg.pattern_match.enabled = True
            cfg.pattern_match.capital = st.session_state["param_signal_pattern_match_capital"]
            cfg.pattern_match.up_threshold = st.session_state["param_signal_pattern_match_up_threshold"]
            cfg.pattern_match.down_threshold = st.session_state["param_signal_pattern_match_down_threshold"]
            cfg.pattern_match.min_matches = st.session_state["param_signal_pattern_match_min_matches"]
            universe = st.session_state.get("universe_pattern_match", "").split() or None
            try:
                bank = load_pattern_bank(Path(cfg.pattern_match.bank_path))
                with st.spinner("Running Pattern Match..."):
                    signal_results["pattern_match"] = run_pattern_strategy_backtest(
                        str(start_date), str(end_date), bank, config=cfg, universe=universe
                    )
            except Exception as e:
                st.error(f"Pattern Match failed: {e}")

        st.session_state.signal_results = signal_results

    meta = st.session_state.results_meta
    mode = st.session_state.results_mode

    if mode == "single" and st.session_state.results and meta:
        results = st.session_state.results
        st.caption(
            f"{meta['ticker']} — {len(results)} strategies, {meta['start']} to {meta['end']} "
            f"({meta['interval']})"
        )

        if st.session_state.get("market_df") is not None:
            render_market_data(st.session_state.market_df, st.session_state.market_ticker)

        perf = metrics_table(results)

        st.subheader("Profit / loss")
        cols = st.columns(min(len(results), 4))
        for i, res in enumerate(results):
            row = perf.iloc[i]
            with cols[i % len(cols)]:
                st.metric(
                    res.strategy_name,
                    f"{row['total_return_pct']:.1f}%",
                    f"CAGR {row['cagr_pct']:.1f}%/yr",
                )

        display_cols = {
            "total_return_pct": "Total return %",
            "cagr_pct": "CAGR %/yr",
            "annualized_vol_pct": "Volatility %/yr",
            "sharpe": "Sharpe",
            "max_drawdown_pct": "Max drawdown %",
            "win_rate_pct": "Win rate %",
            "profit_factor": "Profit factor",
            "num_round_trips": "Round trips",
        }
        st.dataframe(perf[list(display_cols)].rename(columns=display_cols), use_container_width=True)

        st.subheader("Risk — result variance across start dates")
        st.caption(
            f"Return over every rolling {meta['window_days']}-bar window. A wide spread "
            "between best/worst means the outcome depends heavily on when you started, "
            "not just on average performance."
        )
        risk = rolling_window_table(results, meta["window_days"])
        risk_cols = {
            "mean_pct": "Mean %",
            "std_pct": "Std dev %",
            "best_pct": "Best window %",
            "worst_pct": "Worst window %",
            "n_windows": "# windows",
        }
        st.dataframe(risk[list(risk_cols)].rename(columns=risk_cols), use_container_width=True)

        st.subheader("Equity curves")
        fig = go.Figure()
        for i, res in enumerate(results):
            fig.add_trace(
                go.Scatter(
                    x=res.equity_curve.index,
                    y=res.equity_curve.values,
                    mode="lines",
                    name=res.strategy_name,
                    line=dict(color=PALETTE[i % len(PALETTE)], width=2),
                )
            )
        fig.update_layout(
            xaxis_title="Date", yaxis_title="Equity ($)", legend_title="Strategy",
            height=450, hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif mode == "periodic" and st.session_state.periodic_results and meta:
        periodic = st.session_state.periodic_results
        strategy_names = list(periodic.keys())
        st.caption(
            f"{meta['ticker']} — {len(strategy_names)} strategies, {meta['start']} to "
            f"{meta['end']} ({meta['interval']}), repeating every {meta['period_label'].lower()}"
        )

        if st.session_state.get("market_df") is not None:
            render_market_data(st.session_state.market_df, st.session_state.market_ticker)

        period_labels = [pr.label for pr in periodic[strategy_names[0]]]
        selected_period = st.selectbox("Show equity for period", period_labels, index=0)

        st.subheader(f"Equity during {selected_period}")
        st.caption(
            "Each line restarts from your initial cash at the start of this period -- "
            "this shows how a strategy actually traded within it, not just its headline return."
        )
        equity_fig = go.Figure()
        for i, name in enumerate(strategy_names):
            period_result = next(pr for pr in periodic[name] if pr.label == selected_period)
            equity_fig.add_trace(
                go.Scatter(
                    x=period_result.result.equity_curve.index,
                    y=period_result.result.equity_curve.values,
                    mode="lines",
                    name=name,
                    line=dict(color=PALETTE[i % len(PALETTE)], width=2),
                )
            )
        equity_fig.update_layout(
            xaxis_title="Date", yaxis_title="Equity ($)", legend_title="Strategy",
            height=400, hovermode="x unified",
        )
        st.plotly_chart(equity_fig, use_container_width=True)

        st.subheader("Key info by strategy")
        st.caption(
            "Mean/best/worst are the return (%) of a single period; std dev measures how "
            "much that return varies period to period (your 'risk' across repeated trials); "
            "win rate is the share of periods that ended positive."
        )
        summary_rows = {name: periodic_summary(periodic[name]) for name in strategy_names}
        summary_df = pd.DataFrame(summary_rows).T
        summary_cols = {
            "n_periods": "# periods", "mean_pct": "Mean return %", "std_pct": "Std dev %",
            "best_pct": "Best period %", "worst_pct": "Worst period %", "win_rate_pct": "Win rate %",
        }
        st.dataframe(summary_df[list(summary_cols)].rename(columns=summary_cols), use_container_width=True)

        st.subheader("Cumulative profit/loss over time")
        st.caption(
            "Running total of each period's profit/loss, added up one period at a time -- "
            "ends at the same figure as the bar chart below, but shows how it built up."
        )
        pnl_line_fig = go.Figure()
        for i, name in enumerate(strategy_names):
            pnl_line_fig.add_trace(
                go.Scatter(
                    x=[pr.start for pr in periodic[name]],
                    y=cumulative_period_pnls(periodic[name]),
                    mode="lines+markers",
                    name=name,
                    line=dict(color=PALETTE[i % len(PALETTE)], width=2),
                    text=[pr.label for pr in periodic[name]],
                    hovertemplate="%{text}<br>Cumulative P/L: $%{y:,.2f}<extra>%{fullData.name}</extra>",
                )
            )
        pnl_line_fig.update_layout(
            xaxis_title="Period start", yaxis_title="Cumulative profit/loss ($)", legend_title="Strategy",
            height=400, hovermode="x unified",
        )
        st.plotly_chart(pnl_line_fig, use_container_width=True)

        st.subheader("Total profit/loss across the full range")
        st.caption(
            "Each period's profit/loss (ending equity minus that period's starting cash), "
            "added together across every period -- not a compounding total return, since "
            "each period restarted from the same initial cash. Signal strategies (if run) "
            "don't repeat per-period -- their bar is net P&L over the whole range instead."
        )
        pnl_bar_signal_results = st.session_state.get("signal_results") or {}
        pnl_bar_names = list(strategy_names)
        pnl_bar_values = [total_pnl(periodic[name]) for name in strategy_names]
        for name, result in pnl_bar_signal_results.items():
            pnl_bar_names.append(name)
            final_equity = result.equity_curve.iloc[-1] if len(result.equity_curve) else result.initial_cash
            pnl_bar_values.append(final_equity - result.initial_cash)
        pnl_fig = go.Figure(
            go.Bar(
                x=pnl_bar_names,
                y=pnl_bar_values,
                marker_color=[PALETTE[i % len(PALETTE)] for i in range(len(pnl_bar_names))],
            )
        )
        pnl_fig.update_layout(
            yaxis_title="Total profit/loss ($)", height=700, width=bar_chart_width(len(pnl_bar_names))
        )
        st.plotly_chart(pnl_fig, use_container_width=False)

        for name in strategy_names:
            with st.expander(f"Period-by-period detail — {name}"):
                table = periodic_table(periodic[name])
                detail_cols = {
                    "period": "Period", "return_pct": "Return %", "max_drawdown_pct": "Max drawdown %",
                    "num_trades": "Trades", "win_rate_pct": "Win rate %",
                }
                st.dataframe(table[list(detail_cols)].rename(columns=detail_cols), use_container_width=True)
    elif not st.session_state.get("signal_results"):
        st.info("Pick strategies in the Strategy Library tab, then run a backtest.")

    signal_results = st.session_state.get("signal_results") or {}
    if signal_results:
        st.subheader("Signal strategy results (paper trading only)")
        st.caption(
            "Portfolio-level, not shown in the tables/charts above -- each has its own "
            "entry/exit timing (same-day for Gap Rebound, overnight for Whipsaw Fade) "
            "across the universe you set in the Strategy Library tab."
        )

        cols = st.columns(len(signal_results))
        for i, (name, result) in enumerate(signal_results.items()):
            final_equity = result.equity_curve.iloc[-1] if len(result.equity_curve) else result.initial_cash
            wins = [t for t in result.trades if t.net_pnl > 0]
            win_rate = f"{100 * len(wins) / len(result.trades):.0f}% win rate" if result.trades else "0 trades"
            with cols[i]:
                st.metric(name, f"${final_equity - result.initial_cash:+,.2f}", win_rate)

        equity_fig = go.Figure()
        for i, (name, result) in enumerate(signal_results.items()):
            if len(result.equity_curve):
                equity_fig.add_trace(
                    go.Scatter(
                        x=result.equity_curve.index, y=result.equity_curve.values,
                        mode="lines", name=name, line=dict(color=PALETTE[i % len(PALETTE)], width=2),
                    )
                )
        equity_fig.update_layout(
            xaxis_title="Date", yaxis_title="Equity ($)", legend_title="Strategy",
            height=400, hovermode="x unified",
        )
        st.plotly_chart(equity_fig, use_container_width=True)

        for name, result in signal_results.items():
            with st.expander(f"Trade log — {name} ({len(result.trades)} trades)"):
                if result.trades:
                    trade_rows = [
                        {
                            "entry_date": t.date.date(), "exit_date": t.exit_date.date(), "ticker": t.ticker,
                            "signal": t.signal, "entry_price": round(t.entry_price, 2),
                            "exit_price": round(t.exit_price, 2), "shares": round(t.shares, 4),
                            "net_pnl": round(t.net_pnl, 2),
                        }
                        for t in result.trades
                    ]
                    st.dataframe(pd.DataFrame(trade_rows), use_container_width=True)
                else:
                    st.caption("No trades in this range.")

    bar_names: list[str] = []
    bar_returns: list[float] = []
    if mode == "single" and st.session_state.results:
        perf_bar = metrics_table(st.session_state.results)
        bar_names.extend(res.strategy_name for res in st.session_state.results)
        bar_returns.extend(perf_bar["total_return_pct"].tolist())
    if mode != "periodic":
        # Periodic mode already folds signal strategies into its own $ P&L bar chart above --
        # signal strategies don't repeat per-period, so they'd be redundant here too.
        for name, result in signal_results.items():
            bar_names.append(name)
            bar_returns.append(
                100 * (result.equity_curve.iloc[-1] - result.initial_cash) / result.initial_cash
                if len(result.equity_curve) else 0.0
            )

    if bar_names:
        st.subheader("Total return by strategy")
        bar_fig = go.Figure(
            go.Bar(
                x=bar_names,
                y=bar_returns,
                marker_color=[PALETTE[i % len(PALETTE)] for i in range(len(bar_names))],
            )
        )
        bar_fig.update_layout(
            yaxis_title="Total return (%)", height=700, width=bar_chart_width(len(bar_names))
        )
        st.plotly_chart(bar_fig, use_container_width=False)
