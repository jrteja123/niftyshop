"""
app.py — Nifty Momentum Strategy Backtester (Streamlit UI)

Run locally:
    streamlit run app.py

Or deploy to Streamlit Cloud — point at the repo, set Python version 3.10+.
"""

from __future__ import annotations
import datetime as dt
from dataclasses import replace

import pandas as pd
import streamlit as st

from data import (
    UNIVERSE_CONFIG, UNIVERSE_DIR, load_universe, get_prices, get_benchmark,
    get_benchmark_ticker, load_tri_benchmarks,
)
from strategy import StrategyConfig, run_backtest, compute_daily_indicators
from metrics import (
    compute_metrics,
    yearly_breakdown,
    capital_deployment_series,
    enrich_trades_with_entry_info,
    rolling_annualized_returns,
    summarize_rolling_returns,
)
from charts import (
    portfolio_value_chart, drawdown_chart,
    capital_deployment_chart, yearly_returns_chart,
    rolling_returns_timeseries_chart, rolling_returns_distribution_chart,
)


# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Nifty Momentum Backtester",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# SIDEBAR — STRATEGY PARAMETERS
# ---------------------------------------------------------------------------

st.sidebar.title("Strategy Parameters")

# Date defaults: fixed start (below) to today. Use India time: Streamlit Cloud runs
# on UTC, which is still "yesterday" until 05:30 IST.
from zoneinfo import ZoneInfo
default_end = dt.datetime.now(ZoneInfo("Asia/Kolkata")).date()
# Fixed default start so results are comparable from day to day. 2016-02-01
# is the earliest start with a full 12-month warm-up in the bundled data
# (which begins 2015-01-01). Change it in the sidebar for other windows.
default_start = dt.date(2016, 2, 1)

start_date = st.sidebar.date_input(
    "Start Date", value=default_start,
    min_value=dt.date(2010, 1, 1), max_value=default_end,
)
end_date = st.sidebar.date_input(
    "End Date", value=default_end,
    min_value=start_date, max_value=default_end,
)

universe_name = st.sidebar.selectbox(
    "Universe",
    options=list(UNIVERSE_CONFIG.keys()),
    index=1,  # default Nifty 200
)

_pit_path = UNIVERSE_DIR / "history" / f"{UNIVERSE_CONFIG[universe_name][0].replace('ind_', '').replace('list.csv', '')}_pit.csv"
_universe_methods = [
    "Point-in-time proxy (approximation)",
    "Today's constituents (survivorship-biased)",
]
if _pit_path.exists():
    # Official membership history rebuilt from NSE's index-change notices.
    # When it exists it is the default and the liquidity proxy is not used.
    _universe_methods.insert(0, "Point-in-time CSV (official history)")
universe_method = st.sidebar.selectbox(
    "Universe membership",
    options=_universe_methods,
    index=0,
    help=(
        "Point-in-time proxy: for past periods, every Jan/Jul review keeps the "
        "top N stocks by trailing 6-month traded value (from the Nifty 500 "
        "pool), effective Apr/Oct, using only data available at the time. "
        "Removes the 'stocks that later joined the index' look-ahead. From the "
        "latest Apr/Oct review onward, and for the next-rebalance signal, the "
        "official list is used.\n\n"
        "Today's constituents: uses the current list for the whole history "
        "(v5 behaviour). Inflates returns.\n\n"
        f"Point-in-time CSV (official history): the real index membership on "
        f"every date, rebuilt from NSE's index-change notices "
        f"(universes/history/{_pit_path.name}), including stocks that later "
        "left the index, merged or delisted. Used by default when the file exists."
    ),
)
if universe_name == "Nifty 500" and universe_method.startswith("Point-in-time proxy"):
    st.sidebar.caption(
        "ℹ️ The price seed only holds today's Nifty 500, so the proxy cannot "
        "remove survivorship for Nifty 500 itself."
    )

execution_label = st.sidebar.selectbox(
    "Trade execution",
    options=["Next day's open (realistic)", "Same-day close (legacy)"],
    index=0,
    help="Signals use the rebalance day's close. 'Next day's open' fills "
         "trades at the following session's open, which is what you can "
         "actually do. 'Same-day close' assumes you trade at the exact close "
         "the signal was computed on (optimistic).",
)

model_tax = st.sidebar.checkbox(
    "Model Indian capital-gains tax",
    value=True,
    help="FIFO lots; STCG 15% (20% from 23-Jul-2024), LTCG 0% before "
         "Apr-2018, then 10% (12.5% from 23-Jul-2024) above the annual "
         "exemption; loss set-off and carry-forward; 4% cess; tax paid at "
         "the start of each new financial year. Surcharge not modelled.",
)

fund_cost_pct = st.sidebar.number_input(
    "Momentum 30 index fund cost (% per year)", 0.0, 2.0, 0.40, 0.05,
    help="Used for the 'buy an index fund instead' comparison: annual expense "
         "ratio of a Nifty200 Momentum 30 index fund or ETF (direct plans are "
         "roughly 0.3–0.5%). The index itself (TRI) has no costs.",
)

rebalance_mode = st.sidebar.selectbox(
    "Rebalance schedule",
    options=[
        "Every N days",
        "Monthly on day",
        "Weekly on day",
        "Last trading day of month",
        "Last weekday of month",
    ],
    index=3,
    help="How rebalance dates are picked. 'Every N days' = legacy interval; "
         "'Monthly on day' = fixed day-of-month; 'Weekly on day' = fixed weekday "
         "(snaps forward on market holidays); 'Last trading day of month' = "
         "fires on the final NSE trading session each month; 'Last weekday of "
         "month' = fires on the last occurrence of the chosen weekday each month.",
)
rebalance_days = 25
rebalance_day_of_month: int | None = None
rebalance_day_of_week: int | None = None
rebalance_last_weekday: int | None = None
rebalance_last_trading_day: bool = False
_dow_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
if rebalance_mode == "Every N days":
    rebalance_days = st.sidebar.number_input(
        "Rebalance days (calendar)",
        min_value=1, max_value=90, value=30, step=1,
        help="30 = monthly (recommended). Tested: 15-day overfits.",
    )
elif rebalance_mode == "Monthly on day":
    rebalance_day_of_month = st.sidebar.number_input(
        "Day of month",
        min_value=1, max_value=31, value=25, step=1,
        help="Rebalance on this day each month. Snaps to next trading day on "
             "holidays/weekends. Falls back to month's last trading day if "
             "the day-of-month is past the end of a short month.",
    )
elif rebalance_mode == "Weekly on day":
    _selected_dow = st.sidebar.selectbox(
        "Day of week",
        options=_dow_names,
        index=1,  # Tuesday default
        help="Rebalance on this weekday each week. Snaps forward on holidays.",
    )
    rebalance_day_of_week = _dow_names.index(_selected_dow)
    st.sidebar.warning(
        "⚠️ Weekly rebalancing was tested historically and produced worse "
        "OOS returns than 30-day (6.83% vs 9.76% CAGR) due to whipsaw. "
        "Use with caution.",
        icon="⚠️",
    )
elif rebalance_mode == "Last trading day of month":
    rebalance_last_trading_day = True
    st.sidebar.caption(
        "📅 Fires on the final NSE trading session of each calendar month. "
        "Most defensible monthly schedule — no DOM cherry-picking risk."
    )
elif rebalance_mode == "Last weekday of month":
    _selected_last_dow = st.sidebar.selectbox(
        "Weekday",
        options=_dow_names,
        index=4,  # default last Friday of month
        help="Picks the LAST occurrence of this weekday in each month. "
             "Falls back to the month's last trading day if no such weekday "
             "traded that month.",
    )
    rebalance_last_weekday = _dow_names.index(_selected_last_dow)

capital = st.sidebar.number_input(
    "Initial Capital (₹)",
    min_value=1_00_000, max_value=10_00_00_000, value=10_00_000, step=1_00_000,
    format="%d",
)

# --- Seed status panel
from data import load_price_seed, load_benchmark_seed
seed_df = load_price_seed()
bench_seed_df = load_benchmark_seed()
if not seed_df.empty:
    seed_min = seed_df["date"].min().date()
    seed_max = seed_df["date"].max().date()
    n_seed_syms = seed_df["symbol"].nunique()
    st.sidebar.caption(
        f"📦 Seed: {n_seed_syms} symbols, "
        f"{seed_min} → {seed_max}"
    )
else:
    st.sidebar.caption("📦 Seed: empty (will use yfinance)")

use_seed_only = st.sidebar.checkbox(
    "Use seed only (skip all yfinance calls)",
    value=False,
    help=(
        "OFF (default): the app fetches ONLY the gap between your seed's last "
        "date and your end date. First run after a long gap may take a few "
        "minutes; subsequent runs are instant because the seed is updated.\n\n"
        "ON: never call yfinance. End date is clamped to the seed's last date. "
        "Use this if yfinance is throttling you."
    ),
)

with st.sidebar.expander("Advanced Parameters"):
    n_holdings = st.number_input("Number of holdings", 5, 50, 15, 1)
    mom_lookback = st.number_input("Momentum lookback (trading days)",
                                    60, 504, 252, 1)
    mom_skip = st.number_input("Momentum skip (trading days)",
                                0, 60, 21, 1,
                                help="Skip recent days to avoid reversal effect.")
    use_regime = st.checkbox("Use regime filter (go to cash in bear markets)",
                              value=False)
    regime_sma = st.number_input("Regime SMA period (days)",
                                  50, 400, 200, 10)
    sector_cap = st.number_input("Max positions per sector", 1, 100, 5, 1)
    disable_trimming = st.checkbox(
        "Disable trimming (let winners run)",
        value=True,
        help="If checked, the strategy never sells shares of a name that is still in the target list. "
             "Reduces trade count and STCG. Allows portfolio to drift top-heavy over time.",
    )
    min_trade_pct = st.number_input(
        "Min top-up / trim size (% of target position)", 0.0, 50.0, 10.0, 1.0,
        help="Skip adjustments smaller than this share of the target position "
             "size. Avoids tiny trades (e.g. buying 1 share) whose fixed "
             "charges outweigh the benefit. 0 = v5 behaviour.",
    ) / 100
    use_daily_sma_exit = st.checkbox(
        "Daily per-stock SMA exit",
        value=False,
        help="Every trading day between rebalances, exit any held position "
             "whose close falls below its N-day SMA. Acts as a per-stock "
             "trend-following stop (different from the universe-wide regime "
             "filter). Sold names can re-enter at the next scheduled rebalance.",
    )
    daily_sma_exit_period: int | None = None
    if use_daily_sma_exit:
        daily_sma_exit_period = st.number_input(
            "SMA period (days)",
            min_value=20, max_value=300, value=100, step=10,
            help="100 = medium-slow trend signal (recommended). 50 = fast/whippy. "
                 "200 = very slow, only fires on major breakdowns.",
        )
    cost_pct = st.number_input("Round-trip cost (%)",
                                0.0, 1.0, 0.50, 0.05) / 100
    min_price = st.number_input("Min stock price (₹)", 1, 1000, 50, 1)
    min_dollar_vol_cr = st.number_input(
        "Min 20-day median ₹ volume (crores)", 0.1, 100.0, 5.0, 0.5,
    )
    max_daily_move = st.number_input(
        "Max single-day move % (anti-spec filter)",
        1.0, 50.0, 15.0, 1.0,
    ) / 100

run_button = st.sidebar.button("▶️ Run Backtest", type="primary",
                                width="stretch")


# ---------------------------------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------------------------------

st.title("📈 Nifty Momentum Strategy Backtester")
st.markdown(
    "Daily-timeframe 12-1 momentum strategy with sector caps and an optional "
    "market regime filter. Holds the top N momentum stocks from your chosen "
    "universe, rebalanced periodically."
)

with st.expander("⚠️ Backtest caveats — read before trusting results"):
    st.markdown(
        """
        - **Universe:** with *Point-in-time CSV (official history)* (Nifty
          200), each rebalance picks only from the stocks that were in the
          official index on that date, rebuilt from NSE's index-change notices
          since Sep 2021. Every former member is in the price data, including
          HDFC, MINDTREE, ICICI Securities and Tata Motors DVR (delisted; NSE
          prices). A holding that is delisted is closed at its last traded
          price. Before Sep 2021 the history file has no rows, so start dates
          before Oct 2022 (12-month warm-up) only partly benefit.
        - **Proxy (fallback):** ranks by traded value, not free-float market
          cap, so it differs from the real index by a few dozen names, and it
          only knows stocks in the price seed.
        - **Demergers:** Yahoo doesn't adjust for spin-offs (Reliance/Jio
          Financial, ITC/ITC Hotels, Tata Motors CV, Vedanta, ...). The seed
          back-adjusts them (universes/history/corporate_action_adjustments.csv)
          and every top-up re-applies the adjustment.
        - **Benchmarks:** Nifty 200 and Nifty200 Momentum 30 use NSE's Total
          Return Index (dividends reinvested), matching the strategy's
          dividend-adjusted prices. For Nifty 50 / 500 the Yahoo price index
          is used (no dividends, ~1–1.5%/yr lower).
        - **Costs:** default 0.50% round trip (STT, exchange, stamp, GST,
          slippage). DP charges per sell are not modelled separately.
        - **Tax:** modelled when ticked (see sidebar help); assumes the
          highest-slab investor with no other gains or losses.
        - **No fundamentals:** OHLCV only.
        - **Past performance ≠ future returns.** Especially in momentum.
        """
    )


# ---------------------------------------------------------------------------
# BACKTEST EXECUTION
# ---------------------------------------------------------------------------

if not run_button:
    st.info("Configure parameters in the sidebar and click **Run Backtest**.")
    st.stop()


cfg = StrategyConfig(
    capital=float(capital),
    n_holdings=int(n_holdings),
    rebalance_days=int(rebalance_days),
    rebalance_day_of_month=rebalance_day_of_month,
    rebalance_day_of_week=rebalance_day_of_week,
    rebalance_last_weekday=rebalance_last_weekday,
    rebalance_last_trading_day=rebalance_last_trading_day,
    cost_round_trip=float(cost_pct),
    momentum_lookback_td=int(mom_lookback),
    momentum_skip_td=int(mom_skip),
    use_regime_filter=bool(use_regime),
    regime_sma=int(regime_sma),
    min_price=float(min_price),
    min_dollar_vol_20d=float(min_dollar_vol_cr * 1_00_00_000),
    max_daily_move_pct=float(max_daily_move),
    sector_cap=int(sector_cap),
    disable_trimming=bool(disable_trimming),
    min_trade_fraction=float(min_trade_pct),
    daily_sma_exit_period=daily_sma_exit_period,
    start_date=pd.Timestamp(start_date),
    execution="next_open" if execution_label.startswith("Next") else "same_close",
    universe_mode=(
        "pit" if universe_method.startswith("Point-in-time CSV")
        else "liquidity_proxy" if universe_method.startswith("Point-in-time proxy")
        else "current"
    ),
    universe_size={"Nifty 50": 50, "Nifty 200": 200, "Nifty 500": 500}[universe_name],
    model_tax=bool(model_tax),
)

start_str = start_date.strftime("%Y-%m-%d")
end_str = end_date.strftime("%Y-%m-%d")

# Warm-up: load enough history BEFORE the start date for the momentum
# lookback, regime SMA and liquidity ranking. Trading still begins on
# start_date; earlier bars are used for indicators only.
_warm_td = max(
    cfg.momentum_lookback_td + cfg.momentum_skip_td,
    cfg.regime_sma,
    cfg.universe_liquidity_window_td,
    cfg.daily_sma_exit_period or 0,
) + 40
warm_start_str = (pd.Timestamp(start_date) - pd.Timedelta(days=int(_warm_td * 1.5))).strftime("%Y-%m-%d")

# If user opted into seed-only mode, clamp end_str to what the seed has
if use_seed_only and not seed_df.empty:
    seed_max_ts = seed_df["date"].max()
    if pd.Timestamp(end_str) > seed_max_ts:
        clamped_end = seed_max_ts.strftime("%Y-%m-%d")
        st.info(
            f"📦 Seed-only mode: end date clamped from {end_str} to {clamped_end} "
            f"(latest date available in the seed)."
        )
        end_str = clamped_end

# --- Load universe
with st.spinner(f"Loading {universe_name} universe..."):
    try:
        universe = load_universe(universe_name)
        pool = load_universe("Nifty 500")  # sector map + proxy candidate pool
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    sector_map = {}
    _former = UNIVERSE_DIR / "history" / "former_members_sectors.csv"
    if _former.exists():  # sectors for stocks that have left the index
        _fm = pd.read_csv(_former)
        sector_map.update(dict(zip(_fm["Symbol"].str.strip() + ".NS", _fm["Industry"])))
    sector_map.update(dict(zip(pool["yf_symbol"], pool["sector"])))
    sector_map.update(dict(zip(universe["yf_symbol"], universe["sector"])))
    membership_df = None
    official_members = set(universe["yf_symbol"])
    # The official list in universes/ is today's constituents. NSE's
    # semi-annual changes take effect around 1 April and 1 October, so the
    # official list is used from the most recent of those dates.
    _ed = pd.Timestamp(end_str)
    official_effective = max(d for d in (pd.Timestamp(_ed.year, 4, 1), pd.Timestamp(_ed.year, 10, 1),
                                         pd.Timestamp(_ed.year - 1, 10, 1)) if d <= _ed)
    if cfg.universe_mode == "liquidity_proxy":
        # Candidate pool for past periods: today's Nifty 500, the selected
        # universe, AND every stock we hold price history for. Stocks that
        # have since dropped out of the index stay in the backtest (dropping
        # them would re-introduce survivorship bias). Live signals still use
        # only the selected universe's official list.
        seed_syms = set(seed_df["symbol"].unique()) if not seed_df.empty else set()
        symbols = sorted(set(pool["yf_symbol"]) | official_members | seed_syms)
    elif cfg.universe_mode == "pit":
        membership_df = pd.read_csv(_pit_path)
        membership_df["symbol"] = membership_df["symbol"].astype(str).str.strip()
        membership_df.loc[~membership_df["symbol"].str.endswith(".NS"), "symbol"] += ".NS"
        symbols = set(membership_df["symbol"])
        if pd.Timestamp(warm_start_str) < pd.to_datetime(membership_df["effective_date"]).min():
            # Years before the official history: the engine falls back to the
            # liquidity proxy, which needs the wider candidate pool.
            seed_syms = set(seed_df["symbol"].unique()) if not seed_df.empty else set()
            symbols |= set(pool["yf_symbol"]) | seed_syms
        symbols = sorted(symbols)
    else:
        symbols = universe["yf_symbol"].tolist()

# --- Load prices (may trigger yfinance fetch for delta)
progress_placeholder = st.empty()
progress_bar = progress_placeholder.progress(0, text="Loading price data...")

def price_cb(done, total, msg):
    progress_bar.progress(min(done / total, 1.0), text=msg)

try:
    prices = get_prices(symbols, warm_start_str, end_str,
                        progress_callback=price_cb,
                        use_seed_only=use_seed_only)
except Exception as e:
    st.error(f"Price load failed: {e}")
    st.stop()
finally:
    progress_placeholder.empty()

if prices.empty:
    st.error("No price data available for the selected window.")
    st.stop()

_prov_day = prices.attrs.get("provisional_date")
if _prov_day is not None:
    st.warning(
        f"⏳ Yahoo hasn't published the official {_prov_day.date()} daily close yet, so "
        f"that day's prices are **provisional**: built from Yahoo's 5-minute data "
        "(last traded price). NSE's official close can differ slightly, so stocks "
        "near the cut-off could swap. Re-run later to use the official close."
    )

st.success(
    f"Loaded {len(prices):,} bars across {prices['symbol'].nunique()} symbols "
    f"(including warm-up history from {warm_start_str})."
)

# --- Load benchmark (with warm-up so the regime SMA is ready on day one)
benchmark_failed = False
with st.spinner(f"Loading benchmark for {universe_name}..."):
    try:
        bench_close, bench_ticker = get_benchmark(universe_name, warm_start_str, end_str,
                                                   use_seed_only=use_seed_only)
    except Exception as e:
        st.warning(
            f"⚠️ Benchmark load failed: {e}\n\n"
            "**Auto-disabling the regime filter for this run** since it depends "
            "on the benchmark."
        )
        bench_close = pd.Series(dtype=float)
        bench_ticker = "N/A"
        benchmark_failed = True
        if cfg.use_regime_filter:
            cfg.use_regime_filter = False

# --- Compute indicators
with st.spinner("Computing momentum indicators..."):
    prices_with_ind = compute_daily_indicators(prices, cfg)

# --- Run backtest (post-tax main run + pre-tax comparison run)
progress_placeholder = st.empty()
progress_bar = progress_placeholder.progress(0, text="Running backtest...")

def bt_cb(done, total, msg):
    progress_bar.progress(min(done / total, 1.0), text=msg)

try:
    result = run_backtest(
        prices_with_ind, bench_close, sector_map, cfg,
        progress_callback=bt_cb, membership=membership_df,
        current_members=official_members, current_members_effective=official_effective,
    )
    result.benchmark_ticker = bench_ticker
    result_pretax = None
    if cfg.model_tax:
        progress_bar.progress(0, text="Running pre-tax comparison...")
        result_pretax = run_backtest(
            prices_with_ind, bench_close, sector_map, replace(cfg, model_tax=False),
            progress_callback=bt_cb, membership=membership_df,
            current_members=official_members, current_members_effective=official_effective,
        )
except Exception as e:
    st.error(f"Backtest failed: {e}")
    raise
finally:
    progress_placeholder.empty()

for w in result.warnings:
    st.warning(w)

# ---------------------------------------------------------------------------
# RESULTS
# ---------------------------------------------------------------------------

m_strategy = compute_metrics(result.equity, "Strategy")
m_pretax = compute_metrics(result_pretax.equity, "Pre-tax") if result_pretax is not None else None

# --- NSE Total Return Index benchmarks (dividends included, like the
# strategy's adjusted prices). The Yahoo price index is kept for the regime
# filter only.
tri = load_tri_benchmarks(use_seed_only=use_seed_only)
tri_last = tri.index.max() if not tri.empty else None


def _rebase_tri(col: str) -> pd.Series:
    if tri.empty or col not in tri.columns:
        return pd.Series(dtype=float)
    s = tri[col].dropna()
    eq_idx = result.equity.index
    s = s.reindex(s.index.union(eq_idx)).ffill().reindex(eq_idx)
    s = s[s.index <= s.dropna().index.max()].dropna() if s.notna().any() else s.dropna()
    s = s[s.index <= tri_last]
    if s.empty:
        return s
    return s / s.iloc[0] * cfg.capital


mom30_eq = _rebase_tri("nifty200_momentum30_tri")
n200_tri_eq = _rebase_tri("nifty200_tri") if universe_name == "Nifty 200" else pd.Series(dtype=float)
if not n200_tri_eq.empty:
    bench_main, bench_label = n200_tri_eq, "Nifty 200 TRI"
else:
    bench_main, bench_label = result.benchmark, f"{universe_name} ({bench_ticker})"
m_benchmark = compute_metrics(bench_main, bench_label) if not bench_main.empty else {}
m_mom30 = compute_metrics(mom30_eq, "Nifty200 Momentum 30 TRI") if not mom30_eq.empty else {}


def _years(s: pd.Series) -> float:
    return max((s.index[-1] - s.index[0]).days / 365.25, 1e-9)


def _cagr(final: float, years: float) -> float:
    return ((final / cfg.capital) ** (1 / years) - 1) * 100 if final > 0 else -100.0


# "Buy an index fund instead": TRI minus the fund's annual cost, taxed once
# when sold at the end (long-term rates after 12 months, with the exemption).
mom30_fund_after_tax = mom30_fund_cagr_after_tax = None
if not mom30_eq.empty:
    yrs_idx = (mom30_eq.index - mom30_eq.index[0]).days / 365.25
    mom30_fund_eq = mom30_eq * (1 - fund_cost_pct / 100) ** yrs_idx
    gain = mom30_fund_eq.iloc[-1] - cfg.capital
    held = _years(mom30_fund_eq)
    fund_tax = (max(0.0, gain - 1_25_000) * 0.125 if held > 1 else max(0.0, gain) * 0.20) * 1.04
    mom30_fund_after_tax = mom30_fund_eq.iloc[-1] - fund_tax
    mom30_fund_cagr_after_tax = _cagr(mom30_fund_after_tax, held)
strat_liq = result.summary.get("final_value_after_liquidation_tax", m_strategy["final_value"]) \
    if cfg.model_tax else m_strategy["final_value"]
strat_cagr_liq = _cagr(strat_liq, _years(result.equity))

# --- Performance Comparison: 3 columns
st.header("📊 Performance Comparison")
st.caption(
    f"Universe: **{universe_method}** · Execution: **{execution_label}** · "
    f"Tax: **{'modelled' if cfg.model_tax else 'not modelled'}** · "
    f"Regime filter: **{'on' if cfg.use_regime_filter else 'off'}**"
)
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.subheader("🎯 Strategy" + (" (after tax)" if cfg.model_tax else ""))
    st.metric("Total Return", f"{m_strategy['total_return_pct']:+.2f}%")
    st.metric("CAGR", f"{m_strategy['cagr_pct']:+.2f}%",
              delta=(f"{m_pretax['cagr_pct']:+.2f}% before tax" if m_pretax else None),
              delta_color="off")
    st.metric("Sharpe Ratio", f"{m_strategy['sharpe']:.2f}")
    st.metric("Max Drawdown", f"{m_strategy['max_drawdown_pct']:.2f}%")
    st.metric("Final Value", f"₹{m_strategy['final_value']:,.0f}")
    if cfg.model_tax:
        st.metric("Final value if fully sold today (after tax)",
                  f"₹{result.summary['final_value_after_liquidation_tax']:,.0f}",
                  delta=f"{strat_cagr_liq:+.2f}% CAGR", delta_color="off")
        st.caption(f"Tax paid over the backtest: ₹{result.summary['tax_paid']:,.0f}")

with col2:
    st.subheader(f"📉 {bench_label}")
    if m_benchmark:
        st.metric("Total Return", f"{m_benchmark['total_return_pct']:+.2f}%")
        st.metric("CAGR", f"{m_benchmark['cagr_pct']:+.2f}%")
        st.metric("Sharpe Ratio", f"{m_benchmark['sharpe']:.2f}")
        st.metric("Max Drawdown", f"{m_benchmark['max_drawdown_pct']:.2f}%")
        st.metric("Final Value", f"₹{m_benchmark['final_value']:,.0f}")
    else:
        st.info("No benchmark data available.")

with col3:
    st.subheader("🚀 Nifty200 Momentum 30 TRI")
    if m_mom30:
        st.metric("Total Return", f"{m_mom30['total_return_pct']:+.2f}%")
        st.metric("CAGR", f"{m_mom30['cagr_pct']:+.2f}%")
        st.metric("Sharpe Ratio", f"{m_mom30['sharpe']:.2f}")
        st.metric("Max Drawdown", f"{m_mom30['max_drawdown_pct']:.2f}%")
        st.metric("Final Value", f"₹{m_mom30['final_value']:,.0f}")
        st.metric(f"As an index fund ({fund_cost_pct:.2f}% cost), sold today after tax",
                  f"₹{mom30_fund_after_tax:,.0f}",
                  delta=f"{mom30_fund_cagr_after_tax:+.2f}% CAGR", delta_color="off")
    else:
        st.info("Momentum 30 TRI data not available.")

with col4:
    st.subheader("🏆 Strategy vs Benchmarks")
    if m_benchmark:
        st.metric(f"Excess CAGR vs {bench_label}",
                  f"{m_strategy['cagr_pct'] - m_benchmark['cagr_pct']:+.2f}pp")
    if m_mom30:
        st.metric("Excess CAGR vs Momentum 30 TRI",
                  f"{m_strategy['cagr_pct'] - m_mom30['cagr_pct']:+.2f}pp")
        st.metric("Sold today, after tax: strategy − index fund",
                  f"{strat_cagr_liq - mom30_fund_cagr_after_tax:+.2f}pp CAGR",
                  help="The like-for-like test: strategy after all tax (paid and still owed) "
                       "vs holding a Momentum 30 index fund for the same period, after its "
                       "annual cost and long-term tax on sale.")
        st.metric("Max DD vs Momentum 30",
                  f"{m_strategy['max_drawdown_pct'] - m_mom30['max_drawdown_pct']:+.2f}pp")
    st.metric("Total Trades", f"{len(result.trades):,}")

if tri_last is not None and tri_last < result.equity.index[-1]:
    st.caption(f"ℹ️ NSE Total Return Index data available through {tri_last.date()}; "
               "benchmark lines stop there.")

# --- Portfolio value chart
st.header("📈 Portfolio Value")
st.plotly_chart(
    portfolio_value_chart(result.equity, bench_main, universe_name,
                          extra={"Nifty200 Momentum 30 TRI": mom30_eq},
                          benchmark_label=bench_label),
    width="stretch",
)

# --- Drawdown chart
st.plotly_chart(
    drawdown_chart(result.equity, bench_main,
                   extra={"Momentum 30 TRI": mom30_eq}, benchmark_label=bench_label),
    width="stretch",
)

# --- Yearly returns
st.header("📅 Yearly Performance")
yearly = yearly_breakdown(result.equity)
if not yearly.empty:
    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.plotly_chart(yearly_returns_chart(yearly), width="stretch")
    with col_b:
        st.dataframe(yearly, hide_index=True, width="stretch")
    y_cmp = yearly[["year", "return_pct"]].rename(columns={"return_pct": "strategy_after_tax_pct"})
    if result_pretax is not None:
        y_pre = yearly_breakdown(result_pretax.equity)[["year", "return_pct"]].rename(
            columns={"return_pct": "strategy_pre_tax_pct"})
        y_cmp = y_pre.merge(y_cmp, on="year")
    for lbl, ser in ((bench_label, bench_main), ("momentum30_tri", mom30_eq)):
        if ser is not None and not ser.empty:
            yb = yearly_breakdown(ser)[["year", "return_pct"]].rename(
                columns={"return_pct": f"{lbl.lower().replace(' ', '_')}_pct"})
            y_cmp = y_cmp.merge(yb, on="year", how="left")
    st.caption("Strategy vs benchmarks by calendar year. Strategy tax for each financial "
               "year is paid in the following April; index returns are before any tax.")
    st.dataframe(y_cmp, hide_index=True, width="stretch")

# --- Tax
if cfg.model_tax and not result.tax_log.empty:
    st.header("🧾 Capital-Gains Tax by Financial Year")
    tl = result.tax_log.copy()
    tl["paid_on"] = pd.to_datetime(tl["paid_on"]).dt.date
    st.dataframe(tl, hide_index=True, width="stretch")
    st.caption(
        f"Total paid: ₹{result.summary['tax_paid']:,.0f}. Tax still owed if the "
        f"current portfolio were sold today: ₹{result.summary['liquidation_tax_estimate']:,.0f}. "
        "Nearly all exits are short-term (held under 12 months)."
    )

# --- Rolling Returns
st.header("🔄 Rolling Annualized Returns")
st.caption(
    "For every possible start date in the backtest, what annualized return "
    "would you have earned over the next 1 / 3 / 5 years? This stress-tests "
    "the headline CAGR — a single CAGR number hides path-dependence."
)

rolls = {
    "1Y": rolling_annualized_returns(result.equity, 1.0),
    "3Y": rolling_annualized_returns(result.equity, 3.0),
    "5Y": rolling_annualized_returns(result.equity, 5.0),
}
bench_rolls_3y = (
    rolling_annualized_returns(bench_main, 3.0)
    if not bench_main.empty
    else pd.Series(dtype=float)
)

mom30_rolls = {
    k: rolling_annualized_returns(mom30_eq, y) if not mom30_eq.empty else pd.Series(dtype=float)
    for k, y in (("1Y", 1.0), ("3Y", 3.0), ("5Y", 5.0))
}

# Summary table — one row per series and window
summary_rows = []
for label, s in rolls.items():
    summ = summarize_rolling_returns(s)
    summ["window"] = f"Strategy {label}"
    summary_rows.append(summ)
for label, s in mom30_rolls.items():
    if not s.empty:
        summ = summarize_rolling_returns(s)
        summ["window"] = f"Momentum 30 TRI {label}"
        summary_rows.append(summ)

if any(r.get("n_windows", 0) > 0 for r in summary_rows):
    summ_df = pd.DataFrame(summary_rows)
    display_cols = ["window", "n_windows", "min", "p10", "p25", "median",
                    "mean", "p75", "p90", "max", "pct_negative"]
    display_cols = [c for c in display_cols if c in summ_df.columns]
    st.dataframe(
        summ_df[display_cols],
        hide_index=True, width="stretch",
        column_config={
            "n_windows": st.column_config.NumberColumn("n_windows", format="%d"),
            "min": st.column_config.NumberColumn("min", format="%.2f%%"),
            "p10": st.column_config.NumberColumn("p10", format="%.2f%%"),
            "p25": st.column_config.NumberColumn("p25", format="%.2f%%"),
            "median": st.column_config.NumberColumn("median", format="%.2f%%"),
            "mean": st.column_config.NumberColumn("mean", format="%.2f%%"),
            "p75": st.column_config.NumberColumn("p75", format="%.2f%%"),
            "p90": st.column_config.NumberColumn("p90", format="%.2f%%"),
            "max": st.column_config.NumberColumn("max", format="%.2f%%"),
            "pct_negative": st.column_config.NumberColumn("% negative", format="%.1f%%"),
        },
    )

    st.plotly_chart(
        rolling_returns_timeseries_chart(
            rolls, bench_rolls_3y, "3Y",
            extra_rolls={"Momentum 30 TRI 3Y": mom30_rolls["3Y"],
                         "Momentum 30 TRI 5Y": mom30_rolls["5Y"]}),
        width="stretch",
    )
    st.plotly_chart(
        rolling_returns_distribution_chart(rolls),
        width="stretch",
    )
    st.caption(
        "**Reading the chart:** the time-series line is the annualized return "
        "you'd have earned if you started on that date and held for the chosen "
        "window. The histogram shows the *distribution* of those returns — a "
        "tight bell around a positive median means the strategy is robust to "
        "start date; a wide spread or fat negative tail means timing matters."
    )
else:
    st.info(
        "Not enough data for rolling-return windows. Increase the backtest "
        "date range (need at least ~1 year of data for 1Y windows, etc.)."
    )

# --- Capital deployment
st.header("💰 Capital Deployment")
if not result.cash.empty:
    deployed = ((1 - result.cash / result.equity) * 100).clip(lower=0, upper=100).fillna(0)
else:
    deployed = capital_deployment_series(result.equity, result.holdings_log)
st.plotly_chart(capital_deployment_chart(deployed), width="stretch")
_reason = ("the regime filter, " if cfg.use_regime_filter else "") + "waiting for the next-day fill, or too few qualifying stocks"
st.caption(
    f"Strategy was more than half invested on {(deployed > 50).sum()} of {len(deployed)} days "
    f"({100 * (deployed > 50).sum() / len(deployed):.1f}%). Time in cash comes from {_reason}."
)

# --- Next signal (what would the strategy buy at the next rebalance)
st.header("🎯 Next Rebalance Signal")
if cfg.universe_mode == "liquidity_proxy":
    st.caption(
        f"Picked from the official **{universe_name}** list (today's constituents). "
        f"The backtest uses that list from {official_effective.date()} and the "
        "point-in-time proxy for earlier periods."
    )
elif cfg.universe_mode == "current":
    st.caption(f"Picked from the official **{universe_name}** list (today's constituents).")
elif cfg.universe_mode == "pit":
    st.caption(
        f"Picked from the latest row of the official membership history (or the "
        f"official **{universe_name}** CSV if it is newer). Add each NSE review to "
        "universes/history/ when it is announced."
    )
ns = result.next_signal
if ns.get("in_cash"):
    st.warning(
        f"As of {ns['as_of'].date()}: regime filter is **OFF** — strategy "
        "would hold cash. Wait for the regime to turn before deploying capital."
    )
elif ns.get("target_symbols"):
    st.success(
        f"As of {ns['as_of'].date()}: strategy would hold these "
        f"{len(ns['target_symbols'])} stocks at the next rebalance:"
    )
    next_df = pd.DataFrame(ns["target_symbols"])
    st.dataframe(next_df, hide_index=True, width="stretch")
    st.caption(
        "mom_signal_pct = price_1m_ago ÷ price_12m_ago − 1 (12-month return, skipping the "
        "latest month). Prices are dividend/split-adjusted, so they can be lower than the "
        "prices printed on old charts. `rank` counts only stocks that pass the filters."
    )
    if ns.get("next_in_line"):
        with st.expander("Next in line (just missed the cut)"):
            st.dataframe(pd.DataFrame(ns["next_in_line"]), hide_index=True, width="stretch")
    if pd.Timestamp(ns["as_of"]) != pd.Timestamp(ns["as_of"]) + pd.offsets.BMonthEnd(0):
        st.info(
            "ℹ️ This list is based on the latest close, which is **not** a month-end. "
            "The strategy only trades on the last trading day of the month; until then "
            "this is a preview and can still change."
        )
else:
    st.info("No signal data available.")

# --- Current Positions
st.header("📦 Current Positions (end of backtest)")
if not result.final_positions.empty:
    pos = result.final_positions.copy()
    pos = pos.sort_values("pnl_pct", ascending=False)
    st.dataframe(pos, hide_index=True, width="stretch")
    total_invested = pos["invested"].sum()
    total_current = pos["current_value"].sum()
    total_pnl = pos["unrealized_pnl"].sum()
    st.info(
        f"**Total positions:** {len(pos)} · "
        f"**Invested:** ₹{total_invested:,.0f} · "
        f"**Current value:** ₹{total_current:,.0f} · "
        f"**Unrealized P&L:** ₹{total_pnl:+,.0f}"
    )
else:
    st.info("No open positions at the end of the backtest.")

# --- Recent Trades
st.header("📋 Recent Trades")
enriched_trades = enrich_trades_with_entry_info(result.trades)
if not enriched_trades.empty:
    recent = enriched_trades.sort_values("date", ascending=False).head(50).copy()
    recent["date"] = pd.to_datetime(recent["date"]).dt.date
    if "entry_date" in recent.columns:
        recent["entry_date"] = pd.to_datetime(recent["entry_date"]).dt.date
    if "signal_date" in recent.columns:
        recent["signal_date"] = pd.to_datetime(recent["signal_date"]).dt.date
    display_cols = [
        "date", "signal_date", "action", "symbol", "shares", "price", "value",
        "entry_date", "entry_price", "holding_days", "pnl_pct", "realised_gain",
    ]
    display_cols = [c for c in display_cols if c in recent.columns]
    st.dataframe(
        recent[display_cols],
        hide_index=True,
        width="stretch",
        column_config={
            "pnl_pct": st.column_config.NumberColumn("pnl_pct", format="%.2f%%"),
            "entry_price": st.column_config.NumberColumn("entry_price", format="%.2f"),
            "price": st.column_config.NumberColumn("price", format="%.2f"),
            "value": st.column_config.NumberColumn("value", format="%.0f"),
            "holding_days": st.column_config.NumberColumn("holding_days", format="%d"),
        },
    )
    st.caption(
        f"Showing 50 most recent of {len(enriched_trades):,} total trades. "
        "`date` is the fill date; `signal_date` is the close the decision was made on. "
        "Entry and P&L columns are filled on exit rows (FIFO, after costs)."
    )
else:
    st.info("No trades executed.")

# --- Downloads
st.header("⬇️ Download Backtest Data")
col_d1, col_d2, col_d3 = st.columns(3)
with col_d1:
    st.download_button(
        "Download trades (CSV)",
        enriched_trades.to_csv(index=False).encode("utf-8"),
        file_name=f"trades_{universe_name.lower().replace(' ', '')}_{end_str}.csv",
        mime="text/csv",
    )
with col_d2:
    st.download_button(
        "Download equity curve (CSV)",
        result.equity.to_csv().encode("utf-8"),
        file_name=f"equity_{universe_name.lower().replace(' ', '')}_{end_str}.csv",
        mime="text/csv",
    )
if cfg.model_tax and not result.tax_log.empty:
    st.download_button(
        "Download tax log (CSV)",
        result.tax_log.to_csv(index=False).encode("utf-8"),
        file_name=f"tax_{universe_name.lower().replace(' ', '')}_{end_str}.csv",
        mime="text/csv",
    )
with col_d3:
    st.download_button(
        "Download holdings log (CSV)",
        result.holdings_log.to_csv(index=False).encode("utf-8"),
        file_name=f"holdings_{universe_name.lower().replace(' ', '')}_{end_str}.csv",
        mime="text/csv",
    )
