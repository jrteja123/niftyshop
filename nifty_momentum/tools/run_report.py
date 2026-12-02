"""
run_report.py: headless backtests for the review (no Streamlit).

Runs the same engine and the same data pipeline as app.py, for a given price
seed and universe mode, and prints / saves metrics, yearly returns and rolling
returns against Nifty 200 TRI, Nifty200 Momentum 30 TRI and a Momentum 30
index fund.

Example:
  python tools/run_report.py --start 2021-11-30 --end 2026-11-30 --mode pit --regime off
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from strategy import StrategyConfig, compute_daily_indicators, run_backtest  # noqa: E402
from metrics import compute_metrics, rolling_annualized_returns  # noqa: E402

U = HERE / "universes"


def load_csv_universe(name: str) -> pd.DataFrame:
    df = pd.read_csv(U / name)
    df.columns = [c.strip() for c in df.columns]
    return pd.DataFrame({"yf_symbol": df["Symbol"].str.strip() + ".NS", "sector": df["Industry"].str.strip()})


def sector_map_all() -> dict:
    sm = {}
    fm = pd.read_csv(U / "history" / "former_members_sectors.csv")
    sm.update(dict(zip(fm["Symbol"].str.strip() + ".NS", fm["Industry"])))
    for f in ("ind_nifty500list.csv", "ind_nifty200list.csv"):
        u = load_csv_universe(f)
        sm.update(dict(zip(u["yf_symbol"], u["sector"])))
    return sm


def official_effective(end: pd.Timestamp) -> pd.Timestamp:
    return max(d for d in (pd.Timestamp(end.year, 4, 1), pd.Timestamp(end.year, 10, 1),
                           pd.Timestamp(end.year - 1, 10, 1)) if d <= end)


def prepare(seed_path: Path, bench_path: Path, mode: str, start: str, end: str,
            drop_symbols: set[str] | None = None):
    cfg = StrategyConfig(start_date=pd.Timestamp(start), universe_mode=mode, universe_size=200)
    warm_td = max(cfg.momentum_lookback_td + cfg.momentum_skip_td, cfg.regime_sma,
                  cfg.universe_liquidity_window_td) + 40
    warm = pd.Timestamp(start) - pd.Timedelta(days=int(warm_td * 1.5))
    seed = pd.read_parquet(seed_path)
    seed["date"] = pd.to_datetime(seed["date"])
    official = set(load_csv_universe("ind_nifty200list.csv")["yf_symbol"])
    membership = None
    if mode == "liquidity_proxy":
        pool = set(load_csv_universe("ind_nifty500list.csv")["yf_symbol"])
        symbols = pool | official | set(seed["symbol"].unique())
    elif mode == "pit":
        membership = pd.read_csv(U / "history" / "nifty200_pit.csv")
        membership["symbol"] = membership["symbol"].str.strip() + ".NS"
        symbols = set(membership["symbol"])
        if warm < pd.to_datetime(membership["effective_date"]).min():
            # same as app.py: pre-history years need the proxy's candidate pool
            symbols |= set(load_csv_universe("ind_nifty500list.csv")["yf_symbol"]) | official | set(seed["symbol"].unique())
    else:
        symbols = official
    if drop_symbols:
        symbols -= drop_symbols
        if membership is not None:
            membership = membership[~membership["symbol"].isin(drop_symbols)]
    px = seed[seed["symbol"].isin(symbols) & (seed["date"] >= warm) & (seed["date"] <= pd.Timestamp(end))]
    px = px[["date", "open", "high", "low", "close", "volume", "symbol"]].copy()
    ind = compute_daily_indicators(px, cfg)
    b = pd.read_parquet(bench_path)
    b["date"] = pd.to_datetime(b["date"])
    bench = b[b["ticker"] == "^NSEI"].set_index("date")["close"].sort_index()
    bench = bench[(bench.index >= warm) & (bench.index <= pd.Timestamp(end))]
    return dict(ind=ind, bench=bench, membership=membership, official=official,
                eff=official_effective(pd.Timestamp(end)), missing=sorted(symbols - set(px["symbol"])))


def run(prep: dict, regime: bool, tax: bool, mode: str, start: str):
    cfg = StrategyConfig(start_date=pd.Timestamp(start), universe_mode=mode, universe_size=200,
                         use_regime_filter=regime, model_tax=tax)
    return run_backtest(prep["ind"], prep["bench"], SECTORS, cfg, membership=prep["membership"],
                        current_members=prep["official"], current_members_effective=prep["eff"])


def tri_series(idx: pd.DatetimeIndex, col: str, capital: float) -> pd.Series:
    tri = pd.read_csv(HERE / "cache" / "benchmarks_tri.csv", parse_dates=["date"]).set_index("date")[col].dropna()
    s = tri.reindex(tri.index.union(idx)).ffill().reindex(idx).dropna()
    return s / s.iloc[0] * capital


def fund_after_tax(tri_eq: pd.Series, cost: float, capital: float) -> tuple[pd.Series, float]:
    yrs = (tri_eq.index - tri_eq.index[0]).days / 365.25
    eq = tri_eq * (1 - cost) ** yrs
    gain = eq.iloc[-1] - capital
    tax = max(0.0, gain - 1_25_000) * 0.125 * 1.04
    return eq, eq.iloc[-1] - tax


def cagr(v0, v1, years):
    return ((v1 / v0) ** (1 / years) - 1) * 100


def yearly(eq: pd.Series) -> dict:
    out = {}
    for y, g in eq.groupby(eq.index.year):
        prev = eq[eq.index < g.index[0]]
        base = prev.iloc[-1] if len(prev) else g.iloc[0]
        out[int(y)] = round((g.iloc[-1] / base - 1) * 100, 1)
    return out


def rolling(eq: pd.Series, yrs: float) -> pd.Series:
    """Annualised return (%) of every yrs-long window starting on each day."""
    return rolling_annualized_returns(eq, yrs).dropna()


SECTORS = sector_map_all()


def summarize(res_tax, res_pre, label):
    eq = res_tax.equity
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    m = compute_metrics(eq, label)
    m_pre = compute_metrics(res_pre.equity, label)
    liq = res_tax.summary.get("final_value_after_liquidation_tax", eq.iloc[-1])
    return {
        "label": label, "cagr_pre_tax": m_pre["cagr_pct"], "cagr_after_tax": m["cagr_pct"],
        "cagr_after_tax_sold": round(cagr(eq.iloc[0], liq, yrs), 2),
        "max_dd": m["max_drawdown_pct"], "sharpe": m["sharpe"],
        "max_dd_pre": m_pre["max_drawdown_pct"], "sharpe_pre": m_pre["sharpe"],
        "yearly_after_tax": yearly(eq), "yearly_pre_tax": yearly(res_pre.equity),
        "tax_paid": round(float(res_tax.tax_log["tax_incl_cess"].sum()) if len(res_tax.tax_log) else 0.0),
        "n_trades": int(len(res_tax.trades)),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default=str(HERE / "cache" / "prices_seed.parquet"))
    ap.add_argument("--bench", default=str(HERE / "cache" / "benchmarks_seed.parquet"))
    ap.add_argument("--mode", default="pit", choices=["pit", "liquidity_proxy", "current"])
    ap.add_argument("--start", default="2021-11-30")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--regime", default="off", choices=["on", "off"])
    a = ap.parse_args()
    p = prepare(Path(a.seed), Path(a.bench), a.mode, a.start, a.end)
    rt = run(p, a.regime == "on", True, a.mode, a.start)
    rp = run(p, a.regime == "on", False, a.mode, a.start)
    out = summarize(rt, rp, f"{a.mode} regime {a.regime}")
    print(json.dumps(out, indent=1, default=str))
