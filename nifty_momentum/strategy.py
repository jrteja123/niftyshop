"""
strategy.py — v7 Momentum Strategy engine.

v7 (2 Dec 2026)
---------------
- "pit" universe uses the official Nifty 200 history rebuilt from NSE's
  index-change notices (universes/history/nifty200_pit.csv). If the official
  constituent CSV is newer than the history's last row, it is used from its
  effective date (with a warning), so live signals follow today's list.
- Holdings in a stock whose prices end (merged or delisted, e.g. HDFC,
  MINDTREE) are closed at the last traded price at the next rebalance
  ("DELISTED_EXIT") instead of staying unsellable.


Pure functions, no Streamlit dependencies. The Streamlit app calls
run_backtest() with parameters; this module returns structured results
(equity curve, trades, holdings log, tax log) that the UI layer formats.

v6 changes vs v5 (backtest-integrity fixes)
-------------------------------------------
1. Warm-up: the engine accepts price history from BEFORE `cfg.start_date`
   and uses it only for indicators (momentum lookback, regime SMA,
   liquidity ranking). Trading starts on `start_date`, so the first year is
   no longer spent sitting in cash.
2. Execution realism: signals are computed on the close of the rebalance
   day and filled at the NEXT trading day's open (`execution="next_open"`).
   The legacy same-bar fill is still available as `execution="same_close"`.
3. Survivorship / look-ahead in the universe: `universe_mode` can be
     - "current"         : today's constituent list for the whole history (v5 behaviour, biased)
     - "liquidity_proxy" : at each semi-annual review, keep the top
                           `universe_size` names by trailing 6-month average
                           traded value, using only data available at the
                           time (approximates point-in-time index membership)
     - "pit"             : explicit point-in-time membership table
                           (effective_date, symbol) supplied by the caller
4. History guard: a momentum value is only used if the stock has at least
   `lookback + 1` bars AND the lookback bar is not unreasonably old
   (protects against data gaps / suspensions stretching the window).
5. Tax: optional Indian capital-gains model (FIFO lots, STCG/LTCG by sale
   date, set-off and carry-forward, 4% cess, paid at the start of each new FY).
6. Minimum trade size: top-ups and trims smaller than `min_trade_fraction`
   of the target position are skipped (no more 1-share ADDs).
7. Last-trading-day schedule no longer fires a fake rebalance on the last
   available bar of an incomplete month.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# CONFIG DATACLASS — all tunable parameters in one place
# ---------------------------------------------------------------------------

@dataclass
class StrategyConfig:
    """All strategy parameters."""
    capital: float = 10_00_000
    n_holdings: int = 15
    rebalance_days: int = 30
    # Optional explicit schedules. When set, they OVERRIDE rebalance_days.
    rebalance_day_of_month: int | None = None
    rebalance_day_of_week: int | None = None
    rebalance_last_weekday: int | None = None
    rebalance_last_trading_day: bool = True
    cost_round_trip: float = 0.005  # 0.5% round trip (STT + charges + slippage)

    # Momentum signal in trading days
    momentum_lookback_td: int = 252
    momentum_skip_td: int = 21
    # Max calendar span allowed for the lookback window, as a multiple of
    # the nominal span (252 td ~ 365 cal days). Guards against data gaps.
    max_lookback_span_factor: float = 1.25

    # Market-wide regime filter (benchmark > N-day SMA -> invested)
    use_regime_filter: bool = True
    regime_sma: int = 200

    # Per-stock SMA filter (close > own N-day SMA required for selection)
    use_per_stock_sma_filter: bool = False
    per_stock_sma_period: int = 200

    # Quality filters
    min_price: float = 50
    min_dollar_vol_20d: float = 5_00_00_000
    max_daily_move_pct: float = 0.15

    # Sector concentration
    sector_cap: int = 5

    # Position-sizing behaviour
    disable_trimming: bool = True
    # Skip top-ups / trims smaller than this fraction of the target position.
    min_trade_fraction: float = 0.10

    # Daily per-position exits (checked on non-rebalance days)
    daily_ema_exit_period: int | None = None
    daily_sma_exit_period: int | None = None

    # ---- v6 additions ----
    # First day the strategy may trade. Data before this is warm-up only.
    start_date: Optional[pd.Timestamp] = None
    # "next_open" (realistic) or "same_close" (legacy v5)
    execution: str = "next_open"
    # "current" | "liquidity_proxy" | "pit"
    universe_mode: str = "liquidity_proxy"
    universe_size: int = 200
    universe_liquidity_window_td: int = 126
    # Indian capital-gains tax model
    model_tax: bool = True


@dataclass
class BacktestResult:
    """Structured output from run_backtest()."""
    equity: pd.Series                      # daily portfolio value (after tax paid, if modelled)
    trades: pd.DataFrame                   # one row per executed trade
    holdings_log: pd.DataFrame             # one row per rebalance
    final_positions: pd.DataFrame          # current portfolio at end of backtest
    next_signal: dict                      # what would be bought at next rebalance
    benchmark: pd.Series                   # daily benchmark value, rebased to capital
    config: StrategyConfig
    benchmark_ticker: str
    tax_log: pd.DataFrame = field(default_factory=pd.DataFrame)
    cash: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    summary: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# INDICATORS
# ---------------------------------------------------------------------------

def compute_daily_indicators(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """
    Add per-stock rolling indicators (computed on each symbol's own bars,
    so nothing here can see the future):
      - mom_signal: close[t-skip] / close[t-lookback] - 1, NaN when history is
        too short or the lookback window spans too many calendar days
      - max_abs_ret_20d: max abs daily return over the last 20 bars
      - median_dollar_vol_20d: median (close*volume) over the last 20 bars
      - adv_liq: mean (close*volume) over `universe_liquidity_window_td` bars
        (used for the point-in-time liquidity universe)
      - close_above_sma: close > per-stock SMA (optional selection filter)
    """
    lb = int(cfg.momentum_lookback_td)
    sk = int(cfg.momentum_skip_td)
    max_span_days = lb * 365.0 / 252.0 * cfg.max_lookback_span_factor
    liq_win = int(cfg.universe_liquidity_window_td)

    def per_symbol(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values("date").reset_index(drop=True).copy()
        c = g["close"]
        v = g["volume"]

        mom = c.shift(sk) / c.shift(lb) - 1
        span = (g["date"] - g["date"].shift(lb)).dt.days
        mom = mom.where(span <= max_span_days)
        g["mom_signal"] = mom
        g["bars"] = np.arange(1, len(g) + 1)

        ret_1d = c.pct_change().abs()
        g["max_abs_ret_20d"] = ret_1d.rolling(20).max()
        dv = c * v
        g["median_dollar_vol_20d"] = dv.rolling(20).median()
        g["adv_liq"] = dv.rolling(liq_win, min_periods=max(20, liq_win // 2)).mean()

        sma = c.rolling(cfg.per_stock_sma_period).mean()
        g["close_above_sma"] = c > sma
        return g

    parts = []
    for sym, gr in df.groupby("symbol"):
        sub = per_symbol(gr.copy())
        sub["symbol"] = sym
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def build_regime_signal(bench: pd.Series, sma_period: int) -> pd.Series:
    """True when benchmark > sma_period SMA. False before SMA can be computed."""
    sma = bench.rolling(sma_period).mean()
    return bench > sma


# ---------------------------------------------------------------------------
# REBALANCE SCHEDULES
# ---------------------------------------------------------------------------

def generate_rebalance_dates(
    daily_dates: pd.DatetimeIndex,
    rebalance_days: int,
    day_of_month: int | None = None,
    day_of_week: int | None = None,
    last_weekday: int | None = None,
    last_trading_day: bool = False,
) -> list[pd.Timestamp]:
    """Generate rebalance dates, snapped to trading days.

    Schedule precedence (first that's set wins):
      1. last_trading_day  2. last_weekday  3. day_of_week
      4. day_of_month      5. every `rebalance_days` calendar days
    """
    if len(daily_dates) == 0:
        return []
    if last_trading_day:
        return _generate_last_trading_day_of_month_dates(daily_dates)
    if last_weekday is not None:
        return _generate_last_weekday_of_month_dates(daily_dates, int(last_weekday))
    if day_of_week is not None:
        return _generate_weekly_rebalance_dates(daily_dates, int(day_of_week))
    if day_of_month is not None:
        return _generate_monthly_rebalance_dates(daily_dates, int(day_of_month))

    start = daily_dates.min()
    end = daily_dates.max()
    target_dates = pd.date_range(start, end, freq=f"{rebalance_days}D")
    rebal_dates = []
    seen = set()
    for td in target_dates:
        cands = daily_dates[daily_dates >= td]
        if len(cands) > 0 and cands[0] not in seen:
            seen.add(cands[0])
            rebal_dates.append(cands[0])
    return rebal_dates


def _group_by_month(daily_dates) -> dict[tuple[int, int], list[pd.Timestamp]]:
    idx = pd.DatetimeIndex(daily_dates).sort_values()
    grouped: dict[tuple[int, int], list[pd.Timestamp]] = {}
    for d in idx:
        grouped.setdefault((d.year, d.month), []).append(d)
    return grouped


def _month_is_complete(last_day: pd.Timestamp) -> bool:
    """True if no weekday remains in the month after `last_day`.
    (Weekday NSE holidays at month-end are rare; this errs on the side of
    not firing a rebalance on a stale, incomplete final month.)"""
    month_end = last_day + pd.offsets.MonthEnd(0)
    remaining = pd.bdate_range(last_day + pd.Timedelta(days=1), month_end)
    return len(remaining) == 0


def _generate_monthly_rebalance_dates(daily_dates, day_of_month: int) -> list[pd.Timestamp]:
    if not 1 <= day_of_month <= 31:
        raise ValueError(f"day_of_month must be in 1..31, got {day_of_month}")
    grouped = _group_by_month(daily_dates)
    keys = sorted(grouped)
    rebal: list[pd.Timestamp] = []
    for i, key in enumerate(keys):
        days = grouped[key]
        cands = [d for d in days if d.day >= day_of_month]
        if cands:
            rebal.append(cands[0])
        elif i < len(keys) - 1 or _month_is_complete(days[-1]):
            rebal.append(days[-1])
    return rebal


def _generate_last_weekday_of_month_dates(daily_dates, weekday: int) -> list[pd.Timestamp]:
    if not 0 <= weekday <= 6:
        raise ValueError(f"weekday must be in 0..6, got {weekday}")
    grouped = _group_by_month(daily_dates)
    keys = sorted(grouped)
    rebal: list[pd.Timestamp] = []
    for i, key in enumerate(keys):
        days = grouped[key]
        if i == len(keys) - 1 and not _month_is_complete(days[-1]):
            # Final month incomplete: only fire if the true last <weekday>
            # of the month has already traded.
            month_end = days[-1] + pd.offsets.MonthEnd(0)
            later = [d for d in pd.bdate_range(days[-1] + pd.Timedelta(days=1), month_end)
                     if d.weekday() == weekday]
            if later:
                continue
        matches = [d for d in days if d.weekday() == weekday]
        rebal.append(matches[-1] if matches else days[-1])
    return rebal


def _generate_last_trading_day_of_month_dates(daily_dates) -> list[pd.Timestamp]:
    """Last trading day of each year-month. The final month is skipped if
    the data ends before the month does (otherwise the last available bar
    would be mistaken for month-end)."""
    grouped = _group_by_month(daily_dates)
    keys = sorted(grouped)
    out = [grouped[k][-1] for k in keys[:-1]]
    if keys and _month_is_complete(grouped[keys[-1]][-1]):
        out.append(grouped[keys[-1]][-1])
    return out


def _generate_weekly_rebalance_dates(daily_dates, day_of_week: int) -> list[pd.Timestamp]:
    if not 0 <= day_of_week <= 6:
        raise ValueError(f"day_of_week must be in 0..6, got {day_of_week}")
    idx = pd.DatetimeIndex(daily_dates).sort_values()
    iso = idx.isocalendar()
    grouped: dict[tuple[int, int], list[pd.Timestamp]] = {}
    for d, y, w in zip(idx, iso.year, iso.week):
        grouped.setdefault((int(y), int(w)), []).append(d)
    rebal: list[pd.Timestamp] = []
    for key in sorted(grouped):
        days = grouped[key]
        cands = [d for d in days if d.weekday() >= day_of_week]
        rebal.append(cands[0] if cands else days[-1])
    return rebal


# ---------------------------------------------------------------------------
# POINT-IN-TIME UNIVERSE
# ---------------------------------------------------------------------------

def build_liquidity_membership(
    adv_pivot: pd.DataFrame, size: int
) -> list[tuple[pd.Timestamp, frozenset]]:
    """
    Approximate point-in-time index membership, mimicking NSE's semi-annual
    review: rank stocks by trailing average traded value using data up to the
    last trading day of January / July, effective from the first trading day
    of April / October. Uses only information available at the cutoff.

    Returns a sorted list of (effective_date, members).
    """
    dates = adv_pivot.index
    if len(dates) == 0:
        return []
    out: list[tuple[pd.Timestamp, frozenset]] = []

    def members_at(cutoff: pd.Timestamp) -> frozenset:
        row = adv_pivot.loc[cutoff].dropna()
        return frozenset(row.sort_values(ascending=False).index[:size])

    # Initial membership: the first date on which enough symbols have data.
    first_valid = None
    for d in dates:
        if adv_pivot.loc[d].notna().sum() >= min(size, adv_pivot.shape[1]) * 0.5:
            first_valid = d
            break
    if first_valid is None:
        first_valid = dates[-1]
    out.append((first_valid, members_at(first_valid)))

    for year in range(dates.min().year, dates.max().year + 1):
        for cut_month, eff_month in ((1, 4), (7, 10)):
            cut_cands = dates[(dates.year == year) & (dates.month == cut_month)]
            eff_cands = dates[dates >= pd.Timestamp(year, eff_month, 1)]
            if len(cut_cands) == 0 or len(eff_cands) == 0:
                continue
            cutoff = cut_cands[-1]
            eff = eff_cands[0]
            if eff <= first_valid:
                continue
            out.append((eff, members_at(cutoff)))
    out.sort(key=lambda x: x[0])
    return out


def build_pit_membership(membership: pd.DataFrame) -> list[tuple[pd.Timestamp, frozenset]]:
    """membership: DataFrame with columns effective_date, symbol (yf symbols)."""
    m = membership.copy()
    m["effective_date"] = pd.to_datetime(m["effective_date"])
    return [(d, frozenset(g["symbol"])) for d, g in m.groupby("effective_date")]


def members_on(schedule: list[tuple[pd.Timestamp, frozenset]], d: pd.Timestamp) -> frozenset | None:
    """Latest membership effective on or before d (None = no restriction)."""
    if not schedule:
        return None
    cur = schedule[0][1]
    for eff, mem in schedule:
        if eff <= d:
            cur = mem
        else:
            break
    return cur


# ---------------------------------------------------------------------------
# INDIAN CAPITAL-GAINS TAX (listed equity, STT paid)
# ---------------------------------------------------------------------------

BUDGET_2024_CHANGE = pd.Timestamp("2024-07-23")
LTCG_START = pd.Timestamp("2018-04-01")       # LTCG on equity exempt before this
GRANDFATHER_DATE = pd.Timestamp("2018-01-31")  # FMV used for pre-Feb-2018 lots
CESS = 0.04


def fy_of(d: pd.Timestamp) -> int:
    """Indian financial year label: FY starting April of the returned year."""
    return d.year if d.month >= 4 else d.year - 1


def stcg_rate(sale_date: pd.Timestamp) -> float:
    return 0.20 if sale_date >= BUDGET_2024_CHANGE else 0.15


def ltcg_rate(sale_date: pd.Timestamp) -> float:
    if sale_date < LTCG_START:
        return 0.0
    return 0.125 if sale_date >= BUDGET_2024_CHANGE else 0.10


def ltcg_exemption(fy: int) -> float:
    if fy < 2018:
        return float("inf")
    return 1_25_000.0 if fy >= 2024 else 1_00_000.0


def compute_fy_tax(records: list[dict], fy: int, cf_st: float, cf_lt: float) -> tuple[dict, float, float]:
    """
    records: realised gains in the FY, each {date, gain, lt}
    cf_st / cf_lt: brought-forward short / long-term losses.
    Returns (detail dict, new cf_st, new cf_lt).

    Rules: LT loss offsets only LT gains; ST loss offsets ST then LT gains;
    unabsorbed losses carry forward (8-year expiry not modelled). LTCG gets
    the annual exemption. Effective rates are gain-weighted where a FY spans
    a rate change. 4% cess; surcharge and 87A rebate not modelled.
    """
    st = sum(r["gain"] for r in records if not r["lt"])
    lt = sum(r["gain"] for r in records if r["lt"])

    def eff_rate(is_lt: bool, fn) -> float:
        pos = [(r["gain"], fn(r["date"])) for r in records if r["lt"] == is_lt and r["gain"] > 0]
        tot = sum(g for g, _ in pos)
        if tot <= 0:
            return fn(pd.Timestamp(fy + 1, 3, 31))
        return sum(g * rt for g, rt in pos) / tot

    st_rate = eff_rate(False, stcg_rate)
    lt_rate = eff_rate(True, ltcg_rate)

    st_net, lt_net = st, lt
    new_lt_loss = new_st_loss = 0.0
    if lt_net < 0:
        new_lt_loss, lt_net = -lt_net, 0.0
    if st_net < 0:
        off = min(-st_net, lt_net)
        lt_net -= off
        st_net += off
        new_st_loss, st_net = -st_net, 0.0
    # brought-forward losses
    use = min(cf_lt, lt_net); lt_net -= use; cf_lt -= use
    use = min(cf_st, st_net); st_net -= use; cf_st -= use
    use = min(cf_st, lt_net); lt_net -= use; cf_st -= use
    cf_st += new_st_loss
    cf_lt += new_lt_loss

    exempt = ltcg_exemption(fy)
    lt_taxable = max(0.0, lt_net - exempt) if np.isfinite(exempt) else 0.0
    tax = (st_net * st_rate + lt_taxable * lt_rate) * (1 + CESS)
    detail = {
        "fy": f"FY{fy}-{str(fy + 1)[-2:]}",
        "stcg_gross": round(st, 0), "ltcg_gross": round(lt, 0),
        "stcg_taxable": round(st_net, 0), "ltcg_taxable": round(lt_taxable, 0),
        "stcg_rate_pct": round(st_rate * 100, 2), "ltcg_rate_pct": round(lt_rate * 100, 2),
        "tax_incl_cess": round(tax, 0),
        "st_loss_cf": round(cf_st, 0), "lt_loss_cf": round(cf_lt, 0),
    }
    return detail, cf_st, cf_lt


# ---------------------------------------------------------------------------
# BACKTEST ENGINE
# ---------------------------------------------------------------------------

def _select_targets(
    d, mom_pv, maxret_pv, liq_pv, close_pv, sma_pv, sector_map, cfg, allowed
) -> tuple[list[str], int, int, pd.DataFrame]:
    """Rank candidates at the close of day d. Returns (targets, n_pre, n_post, ranked_df)."""
    mom = mom_pv.loc[d].dropna()
    if allowed is not None:
        mom = mom[mom.index.isin(allowed)]
    cands = pd.DataFrame({
        "mom_signal": mom,
        "max_abs_ret_20d": maxret_pv.loc[d].reindex(mom.index),
        "median_dollar_vol_20d": liq_pv.loc[d].reindex(mom.index),
        "close": close_pv.loc[d].reindex(mom.index),
    })
    n_pre = len(cands)
    cands = cands[
        (cands["close"] >= cfg.min_price)
        & (cands["median_dollar_vol_20d"] >= cfg.min_dollar_vol_20d)
        & (cands["max_abs_ret_20d"] <= cfg.max_daily_move_pct)
        & (cands["mom_signal"] > 0)
    ]
    if cfg.use_per_stock_sma_filter and sma_pv is not None and d in sma_pv.index:
        above = sma_pv.loc[d].reindex(cands.index).fillna(False).astype(bool)
        cands = cands[above]
    n_post = len(cands)
    cands = cands.sort_values("mom_signal", ascending=False)

    targets: list[str] = []
    counts: dict[str, int] = {}
    for sym in cands.index:
        if len(targets) >= cfg.n_holdings:
            break
        sec = sector_map.get(sym, "Unknown")
        if counts.get(sec, 0) >= cfg.sector_cap:
            continue
        targets.append(sym)
        counts[sec] = counts.get(sec, 0) + 1
    return targets, n_pre, n_post, cands


def run_backtest(
    daily_df: pd.DataFrame,
    benchmark: pd.Series,
    sector_map: dict,
    cfg: StrategyConfig,
    progress_callback: Optional[Callable] = None,
    membership: Optional[pd.DataFrame] = None,
    current_members: Optional[set] = None,
    current_members_effective: Optional[pd.Timestamp] = None,
) -> BacktestResult:
    """
    Run the momentum backtest.

    daily_df: long-format OHLCV with indicators from compute_daily_indicators().
              May (should) include warm-up history before cfg.start_date.
    benchmark: daily close series (also used for the regime filter). Should
               include warm-up history too.
    sector_map: {yf_symbol: sector} for the sector cap.
    membership: optional point-in-time table (effective_date, symbol), used
                when cfg.universe_mode == "pit".
    current_members / current_members_effective: the official constituent
                list and the date it took effect. In "liquidity_proxy" mode the
                proxy is only used for periods BEFORE that date; from it onward
                (including the next-rebalance signal) the official list is used,
                because today's membership is known and carries no look-ahead.
    """
    warnings_out: list[str] = []
    c_half = cfg.cost_round_trip / 2.0

    def prog(i, msg):
        if progress_callback:
            progress_callback(i, 5, msg)

    prog(1, "building pivots...")
    pv = lambda col: daily_df.pivot_table(index="date", columns="symbol", values=col, aggfunc="last").sort_index()
    close_raw = pv("close")
    all_dates = close_raw.index
    open_raw = pv("open").reindex(all_dates) if "open" in daily_df.columns else close_raw.copy()
    close_ff = close_raw.ffill()
    mom_pv = pv("mom_signal").reindex(all_dates)
    maxret_pv = pv("max_abs_ret_20d").reindex(all_dates)
    liq_pv = pv("median_dollar_vol_20d").reindex(all_dates)
    sma_pv = pv("close_above_sma").reindex(all_dates) if "close_above_sma" in daily_df.columns else None

    # ---- universe schedule
    universe_schedule: list[tuple[pd.Timestamp, frozenset]] = []
    if cfg.universe_mode == "liquidity_proxy":
        adv_pv = pv("adv_liq").reindex(all_dates)
        universe_schedule = build_liquidity_membership(adv_pv, int(cfg.universe_size))
        if current_members:
            eff = pd.Timestamp(current_members_effective) if current_members_effective is not None else all_dates[-1]
            universe_schedule = [x for x in universe_schedule if x[0] < eff]
            universe_schedule.append((eff, frozenset(current_members)))
    elif cfg.universe_mode == "pit":
        if membership is None or membership.empty:
            warnings_out.append("PIT universe requested but no membership table supplied; using current list.")
        else:
            universe_schedule = build_pit_membership(membership)
            # Before the history's first row (30 Sep 2021 for Nifty 200) there is
            # no official membership: use the liquidity proxy for those dates
            # rather than projecting the 2021 list backwards (look-ahead).
            first_eff = universe_schedule[0][0]
            if all_dates.min() < first_eff:
                adv_pv = pv("adv_liq").reindex(all_dates)
                proxy = [x for x in build_liquidity_membership(adv_pv, int(cfg.universe_size)) if x[0] < first_eff]
                if proxy:
                    universe_schedule = proxy + universe_schedule
                    if pd.Timestamp(cfg.start_date or all_dates.min()) < first_eff:
                        warnings_out.append(
                            f"Official membership history starts {first_eff.date()}; earlier "
                            "rebalances use the liquidity proxy.")
            # If the official constituent CSV is newer than the last row of the
            # history file (a review the history hasn't been updated for), use
            # it from its effective date so live signals follow today's list.
            if current_members and current_members_effective is not None:
                eff = pd.Timestamp(current_members_effective)
                last_eff, last_mem = universe_schedule[-1]
                if eff > last_eff and frozenset(current_members) != last_mem:
                    universe_schedule.append((eff, frozenset(current_members)))
                    warnings_out.append(
                        f"Official constituent list differs from the last row of the "
                        f"point-in-time history ({last_eff.date()}); using the official list "
                        f"from {eff.date()}. Add the new review to the history file.")

    # ---- simulation window
    start = pd.Timestamp(cfg.start_date) if cfg.start_date is not None else all_dates.min()
    sim_dates = all_dates[all_dates >= start]
    if len(sim_dates) == 0:
        raise ValueError("No trading days on/after start_date in the supplied data.")
    warm_bars = (all_dates < start).sum()
    need = int(cfg.momentum_lookback_td) + 1
    if warm_bars < need:
        warnings_out.append(
            f"Only {warm_bars} warm-up bars before the start date (need ~{need}); "
            "early rebalances may have few or no momentum candidates."
        )

    # ---- regime
    if cfg.use_regime_filter and benchmark is not None and len(benchmark) > 0:
        regime = build_regime_signal(benchmark.sort_index(), cfg.regime_sma)
        regime_daily = regime.reindex(all_dates, method="ffill").fillna(False).astype(bool)
    else:
        if cfg.use_regime_filter:
            warnings_out.append("Regime filter requested but benchmark is empty; staying invested.")
        regime_daily = pd.Series(True, index=all_dates)

    rebal_dates = set(generate_rebalance_dates(
        sim_dates, cfg.rebalance_days,
        day_of_month=cfg.rebalance_day_of_month,
        day_of_week=cfg.rebalance_day_of_week,
        last_weekday=cfg.rebalance_last_weekday,
        last_trading_day=cfg.rebalance_last_trading_day,
    ))

    ema_pv = sma_exit_pv = None
    if cfg.daily_ema_exit_period:
        ema_pv = close_ff.ewm(span=int(cfg.daily_ema_exit_period), adjust=False).mean()
    if cfg.daily_sma_exit_period:
        p = int(cfg.daily_sma_exit_period)
        sma_exit_pv = close_ff.rolling(p, min_periods=p).mean()

    # ---- state
    cash = float(cfg.capital)
    lots: dict[str, list[list]] = {}          # sym -> [[shares, cost_ps, buy_date], ...]
    trade_log: list[dict] = []
    holdings_log: list[dict] = []
    tax_log: list[dict] = []
    realised: dict[int, list[dict]] = {}       # fy -> records
    cf_st = cf_lt = 0.0
    tax_paid_total = 0.0
    equity: dict[pd.Timestamp, float] = {}
    cash_hist: dict[pd.Timestamp, float] = {}
    pending_rebalance: Optional[dict] = None   # signal awaiting next-open execution
    pending_exits: dict[str, str] = {}         # sym -> reason
    gf_px = close_ff.loc[:GRANDFATHER_DATE].iloc[-1] if (close_ff.index <= GRANDFATHER_DATE).any() else None

    def shares_of(sym) -> int:
        return int(sum(l[0] for l in lots.get(sym, [])))

    def mark_px(sym, d) -> float:
        v = close_ff.at[d, sym] if sym in close_ff.columns else np.nan
        return float(v) if pd.notna(v) else np.nan

    def exec_px(sym, d, at_open: bool) -> float:
        frame = open_raw if at_open else close_raw
        v = frame.at[d, sym] if sym in frame.columns else np.nan
        return float(v) if pd.notna(v) and v > 0 else np.nan

    # Stocks whose price history ends well before the data does (merged or
    # delisted: HDFC, MINDTREE, ...). A holding in one of them is closed at its
    # last traded price instead of being stuck unsellable forever (holders
    # received the acquirer's shares at that value).
    _last_bar = close_raw.apply(lambda s: s.last_valid_index())
    _ended_before = all_dates[max(0, len(all_dates) - 6)]

    def delisted_px(sym, d) -> float:
        lb = _last_bar.get(sym)
        if lb is None or pd.isna(lb) or lb >= _ended_before or lb >= d:
            return np.nan
        return float(close_raw.at[lb, sym])

    def do_buy(sym, sh, px, d, label, signal_date):
        nonlocal cash
        cost_ps = px * (1 + c_half)
        cash -= sh * cost_ps
        lots.setdefault(sym, []).append([sh, cost_ps, d])
        trade_log.append({
            "date": d, "signal_date": signal_date, "action": label, "symbol": sym,
            "shares": int(sh), "price": float(px), "value": float(sh * px),
        })

    def do_sell(sym, sh, px, d, label, signal_date):
        nonlocal cash
        proceeds_ps = px * (1 - c_half)
        cash += sh * proceeds_ps
        remaining = sh
        gain_total = 0.0
        cost_total = 0.0
        first_buy = None
        while remaining > 0 and lots.get(sym):
            lot = lots[sym][0]
            take = min(remaining, lot[0])
            cost_ps = lot[1]
            if gf_px is not None and lot[2] <= GRANDFATHER_DATE and d >= LTCG_START:
                fmv = gf_px.get(sym, np.nan)
                if pd.notna(fmv):
                    # grandfathering: cost = max(actual cost, min(FMV, sale price))
                    cost_ps = max(cost_ps, min(float(fmv), proceeds_ps))
            gain = take * (proceeds_ps - cost_ps)
            is_lt = (d - lot[2]).days > 365
            realised.setdefault(fy_of(d), []).append({"date": d, "gain": gain, "lt": is_lt})
            gain_total += gain
            cost_total += take * lot[1]
            first_buy = first_buy or lot[2]
            lot[0] -= take
            remaining -= take
            if lot[0] <= 0:
                lots[sym].pop(0)
        if not lots.get(sym):
            lots.pop(sym, None)
        trade_log.append({
            "date": d, "signal_date": signal_date, "action": label, "symbol": sym,
            "shares": int(sh), "price": float(px), "value": float(sh * px),
            "realised_gain": round(gain_total, 0),
            "pnl_pct": round(gain_total / cost_total * 100, 2) if cost_total > 0 else None,
            "holding_days": (d - first_buy).days if first_buy is not None else None,
        })

    def execute_rebalance(order: dict, d, at_open: bool):
        """Sell non-targets, then size targets at today's execution prices."""
        targets = order["targets"]
        sig = order["signal_date"]
        for sym in list(lots.keys()):
            if sym in targets:
                continue
            px = exec_px(sym, d, at_open)
            if np.isnan(px):
                dpx = delisted_px(sym, d)
                if not np.isnan(dpx):
                    do_sell(sym, shares_of(sym), dpx, d, "DELISTED_EXIT", sig)
                    continue
                pending_exits[sym] = "SELL"     # no bar today; retry next day
                continue
            do_sell(sym, shares_of(sym), px, d, "SELL", sig)
        if not targets:
            return
        port_val = cash
        for sym in lots:
            px = exec_px(sym, d, at_open)
            port_val += shares_of(sym) * (px if not np.isnan(px) else mark_px(sym, d))
        tgt_val = port_val / len(targets)
        for sym in targets:
            px = exec_px(sym, d, at_open)
            if np.isnan(px):
                continue
            cur = shares_of(sym)
            gap = tgt_val - cur * px
            if cur == 0 or gap > cfg.min_trade_fraction * tgt_val:
                want = int(gap / px)
                afford = int(max(cash, 0) / (px * (1 + c_half)))
                sh = min(want, afford)
                if sh > 0:
                    do_buy(sym, sh, px, d, "BUY" if cur == 0 else "ADD", sig)
            elif (not cfg.disable_trimming) and gap < -cfg.min_trade_fraction * tgt_val:
                sh = int(-gap / px)
                if 0 < sh < cur:
                    do_sell(sym, sh, px, d, "TRIM", sig)

    def pay_tax(amount: float, d, at_open: bool):
        """Pay tax from cash; if short, sell holdings pro-rata."""
        nonlocal cash, tax_paid_total
        shortfall = amount - cash
        if shortfall > 0 and lots:
            vals = {s: shares_of(s) * mark_px(s, d) for s in lots}
            tot = sum(v for v in vals.values() if pd.notna(v))
            for s, v in list(vals.items()):
                if not tot or pd.isna(v):
                    continue
                px = exec_px(s, d, at_open)
                px = px if not np.isnan(px) else mark_px(s, d)
                sh = min(shares_of(s), int(np.ceil(shortfall * (v / tot) / (px * (1 - c_half)))))
                if sh > 0:
                    do_sell(s, sh, px, d, "TAX_SELL", d)
        cash -= amount
        tax_paid_total += amount

    prog(3, f"simulating {len(sim_dates)} days, {len(rebal_dates)} rebalances...")
    at_open = cfg.execution == "next_open"
    prev_fy = fy_of(sim_dates[0])

    for d in sim_dates:
        # 1) tax for the previous FY, paid on the first trading day of a new FY
        fy = fy_of(d)
        if cfg.model_tax and fy != prev_fy:
            detail, cf_st, cf_lt = compute_fy_tax(realised.get(prev_fy, []), prev_fy, cf_st, cf_lt)
            detail["paid_on"] = d
            tax_log.append(detail)
            if detail["tax_incl_cess"] > 0:
                pay_tax(float(detail["tax_incl_cess"]), d, at_open)
        prev_fy = fy

        # 2) execute yesterday's signals at today's open
        if at_open:
            for sym, reason in list(pending_exits.items()):
                if sym not in lots:
                    pending_exits.pop(sym, None)
                    continue
                px = exec_px(sym, d, True)
                if np.isnan(px) and not np.isnan(delisted_px(sym, d)):
                    px, reason = delisted_px(sym, d), "DELISTED_EXIT"
                if not np.isnan(px):
                    do_sell(sym, shares_of(sym), px, d, reason, d)
                    pending_exits.pop(sym, None)
            if pending_rebalance is not None:
                pending_exits.clear()
                execute_rebalance(pending_rebalance, d, True)
                pending_rebalance = None

        elif pending_exits:
            # same-close mode: retry sells that had no bar earlier
            for sym, reason in list(pending_exits.items()):
                px = exec_px(sym, d, False)
                if sym in lots and not np.isnan(px):
                    do_sell(sym, shares_of(sym), px, d, reason, d)
                if sym not in lots:
                    pending_exits.pop(sym, None)

        # 3) signals at today's close
        if d in rebal_dates:
            allowed = members_on(universe_schedule, d)
            targets, n_pre, n_post, _ = _select_targets(
                d, mom_pv, maxret_pv, liq_pv, close_ff, sma_pv, sector_map, cfg, allowed)
            invested = bool(regime_daily.loc[d])
            if not invested:
                targets = []
            order = {"targets": targets, "signal_date": d}
            if at_open:
                pending_rebalance = order
            else:
                execute_rebalance(order, d, False)
            pv_now = cash + sum(shares_of(s) * mark_px(s, d) for s in lots)
            holdings_log.append({
                "date": d,
                "regime_invested": invested,
                "universe_size": len(allowed) if allowed is not None else None,
                "n_target": len(targets),
                "n_held_after": len(lots) if not at_open else None,
                "candidates_pre_filter": n_pre,
                "candidates_post_filter": n_post,
                "portfolio_value": pv_now,
                "cash": cash,
                "top_5": ", ".join(targets[:5]) if targets else "CASH",
            })
        elif (ema_pv is not None or sma_exit_pv is not None) and lots:
            for sym in list(lots.keys()):
                px = close_raw.at[d, sym] if sym in close_raw.columns else np.nan
                if pd.isna(px):
                    continue
                reason = None
                if ema_pv is not None and pd.notna(ema_pv.at[d, sym]) and px < ema_pv.at[d, sym]:
                    reason = "EMA_EXIT"
                elif sma_exit_pv is not None and pd.notna(sma_exit_pv.at[d, sym]) and px < sma_exit_pv.at[d, sym]:
                    reason = "SMA_EXIT"
                if reason:
                    if at_open:
                        pending_exits[sym] = reason
                    else:
                        do_sell(sym, shares_of(sym), float(px), d, reason, d)

        # 4) mark to market at close
        cash_hist[d] = cash
        equity[d] = cash + sum(shares_of(s) * (mark_px(s, d) if pd.notna(mark_px(s, d)) else 0.0) for s in lots)

    prog(4, "summarising...")
    equity_s = pd.Series(equity).sort_index()
    last_date = sim_dates[-1]

    # ---- liquidation tax estimate (current FY realised + selling everything now)
    liq_tax = 0.0
    if cfg.model_tax:
        hypo = list(realised.get(fy_of(last_date), []))
        for sym, ls in lots.items():
            px = mark_px(sym, last_date) * (1 - c_half)
            for sh, cost_ps, bd in ls:
                hypo.append({"date": last_date, "gain": sh * (px - cost_ps), "lt": (last_date - bd).days > 365})
        det, _, _ = compute_fy_tax(hypo, fy_of(last_date), cf_st, cf_lt)
        liq_tax = float(det["tax_incl_cess"])

    # ---- final positions
    rows = []
    for sym, ls in lots.items():
        sh = sum(l[0] for l in ls)
        cost = sum(l[0] * l[1] for l in ls)
        px = mark_px(sym, last_date)
        rows.append({
            "symbol": sym, "entry_date": min(l[2] for l in ls), "shares": int(sh),
            "avg_cost": round(cost / sh, 2), "current_price": round(px, 2),
            "invested": round(cost, 0), "current_value": round(sh * px, 0),
            "unrealized_pnl": round(sh * px - cost, 0),
            "pnl_pct": round((sh * px / cost - 1) * 100, 2) if cost > 0 else 0,
            "sector": sector_map.get(sym, "Unknown"),
        })
    final_positions = pd.DataFrame(rows)

    # ---- next signal (as of last close)
    try:
        allowed = members_on(universe_schedule, last_date)
        if cfg.universe_mode == "liquidity_proxy" and current_members:
            allowed = frozenset(current_members)  # live decisions use today's official list
        tg, _, _, ranked = _select_targets(last_date, mom_pv, maxret_pv, liq_pv, close_ff,
                                           sma_pv, sector_map, cfg, allowed)
        inv = bool(regime_daily.loc[last_date])
        lb, sk = int(cfg.momentum_lookback_td), int(cfg.momentum_skip_td)

        def audit(sym):
            """Prices and dates the momentum number was computed from, so a
            signal can be checked against any chart."""
            ser = close_raw[sym].loc[:last_date].dropna()
            row = {"symbol": sym, "rank": int(ranked.index.get_loc(sym)) + 1,
                   "mom_signal_pct": round(ranked.loc[sym, "mom_signal"] * 100, 2),
                   "sector": sector_map.get(sym, "Unknown")}
            if len(ser) > lb:
                row.update({
                    "price_now": round(float(ser.iloc[-1]), 2), "date_now": ser.index[-1].date(),
                    "price_1m_ago": round(float(ser.iloc[-1 - sk]), 2), "date_1m_ago": ser.index[-1 - sk].date(),
                    "price_12m_ago": round(float(ser.iloc[-1 - lb]), 2), "date_12m_ago": ser.index[-1 - lb].date(),
                })
            return row

        chosen = set(tg)
        next_signal = {
            "as_of": last_date, "in_cash": not inv, "regime_invested": inv,
            "target_symbols": [audit(s) for s in tg],
            # the next five qualifying stocks that just missed the cut
            "next_in_line": [audit(s) for s in ranked.index if s not in chosen][:5],
        }
    except Exception as e:  # pragma: no cover
        next_signal = {"as_of": last_date, "in_cash": False, "target_symbols": [], "error": str(e)}

    # ---- benchmark rebased to capital at sim start
    bench_eq = pd.Series(dtype=float)
    if benchmark is not None and len(benchmark) > 0:
        b = benchmark.sort_index().reindex(equity_s.index, method="ffill")
        if b.notna().any():
            bench_eq = b / b.dropna().iloc[0] * cfg.capital

    trades_df = pd.DataFrame(trade_log)
    if trades_df.empty:
        trades_df = pd.DataFrame(columns=["date", "signal_date", "action", "symbol", "shares", "price", "value"])
    else:
        trades_df["date"] = pd.to_datetime(trades_df["date"])

    summary = {
        "tax_paid": round(tax_paid_total, 0),
        "liquidation_tax_estimate": round(liq_tax, 0),
        "final_value_after_liquidation_tax": round(float(equity_s.iloc[-1]) - liq_tax, 0),
        "warmup_bars": int(warm_bars),
        "n_rebalances": len(rebal_dates),
        "universe_mode": cfg.universe_mode,
        "execution": cfg.execution,
    }
    prog(5, "done.")
    return BacktestResult(
        equity=equity_s,
        trades=trades_df,
        holdings_log=pd.DataFrame(holdings_log),
        final_positions=final_positions,
        next_signal=next_signal,
        benchmark=bench_eq,
        config=cfg,
        benchmark_ticker="",
        tax_log=pd.DataFrame(tax_log),
        cash=pd.Series(cash_hist).sort_index(),
        summary=summary,
        warnings=warnings_out,
    )
