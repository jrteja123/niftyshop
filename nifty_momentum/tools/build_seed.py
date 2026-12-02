"""
build_seed.py: rebuild cache/prices_seed.parquet from ONE fresh full download.

Inputs (raw files saved by the browser download, see tools/README.md):
  --yahoo  nifty_prices_raw_YYYYMMDD.json.gz
           {"stocks": {SYM: {t, o, h, l, c, v, a, ev}}, "indices": {TICKER: {t, c}}}
           Yahoo v8 chart data: OHLC split-adjusted, `a` = dividend+split adjusted close.
  --nse    nifty_prices_nse_delisted_YYYYMMDD.json.gz
           {"prices": {SYM: [[date, open, high, low, close, volume, prev_close, series], ...]},
            "corp_actions": {SYM: [...]}}
           NSE historical data (unadjusted) for stocks Yahoo has no history for.

What it does
  1. Yahoo stocks: adjusted OHLC = raw OHLC x (adjclose / close), one pass, one
     adjustment date for every symbol (no adjustment drift).
  2. NSE stocks: split/bonus factors from NSE's own previous-close field
     (prev_close on the ex-date is the adjusted base price), dividend factors
     from NSE corporate actions; back-adjusted the same way Yahoo does.
  3. Demergers (Yahoo does not adjust them): every gap > GAP_PCT between a
     close and the next open is listed. Gaps on known demerger ex-dates are
     back-adjusted with factor = ex-date open / previous close, written to
     universes/history/corporate_action_adjustments.csv.
  4. QA report: splits/bonuses seen, every remaining big gap, short histories.

Usage:
  python tools/build_seed.py --yahoo ~/Downloads/nifty_prices_raw_20261202.json.gz \
                             --nse ~/Downloads/nifty_prices_nse_delisted_20261202.json.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
HIST = HERE / "universes" / "history"
GAP_PCT = 0.20

# Demergers / spin-offs (parent symbol, ex-date) from NSE Indices "corporate
# action adjustment" press releases and company announcements. Yahoo leaves
# the parent's price un-adjusted, which shows up as a one-day drop.
DEMERGERS = [
    ("GMRAIRPORT", "2022-01-03", "GMR Power & Urban Infra demerged"),
    ("MOTHERSON", "2022-01-05", "Motherson Sumi Wiring India demerged"),
    ("PEL", "2022-08-30", "Piramal Pharma demerged"),
    ("NMDC", "2022-10-28", "NMDC Steel demerged"),
    ("AARTIIND", "2022-12-28", "Aarti Pharmalabs demerged"),
    ("RELIANCE", "2023-07-20", "Jio Financial Services demerged"),
    ("SANOFI", "2024-06-04", "Sanofi Consumer Healthcare demerged"),
    ("ITC", "2025-01-06", "ITC Hotels demerged"),
    # SIEMENS (Siemens Energy, Apr 2025): Yahoo already adjusted; the nearest
    # big down-day is the 4-Apr-2025 tariff sell-off, so it is not listed.
    ("SCI", "2023-03-31", "Shipping Corp Land and Assets demerged"),
    ("HEG", "2026-09-07", "HEG demerger (NSE corporate action adjustment, Sep 2026)"),
    ("ABFRL", "2025-05-22", "Aditya Birla Lifestyle Brands demerged"),
    ("TMPV", "2025-10-14", "Tata Motors CV business demerged (TMCV)"),
    ("HINDUNILVR", "2025-12-05", "Kwality Wall's (India) demerged"),
    ("VEDL", "2026-05-01", "Vedanta demerged into 5 companies"),
]


# Yahoo artefacts that the generic checks can't classify (upward jumps).
MANUAL_FIXES = [
    ("MOTHERSON", "2022-01-14", "Yahoo over-adjusted pre-demerger (MSWIL) history: fake +35% jump on 14 Jan 2022"),
]


def load_yahoo(path: Path):
    raw = json.load(gzip.open(path, "rt"))
    rows, events = [], []
    for sym, d in raw["stocks"].items():
        t = pd.to_datetime(np.array(d["t"], dtype="int64") + 19800, unit="s").normalize()  # IST date
        df = pd.DataFrame({"date": t, "open": d["o"], "high": d["h"], "low": d["l"],
                           "close": d["c"], "volume": d["v"], "adj": d["a"]})
        df = df.dropna(subset=["close", "adj"])
        df = df[(df["close"] > 0)]
        f = df["adj"] / df["close"]
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * f
        df["open"] = df["open"].fillna(df["close"])
        df["high"] = df["high"].fillna(df[["open", "close"]].max(axis=1))
        df["low"] = df["low"].fillna(df[["open", "close"]].min(axis=1))
        df["volume"] = df["volume"].fillna(0)
        df["symbol"] = sym + ".NS"
        rows.append(df.drop(columns="adj").drop_duplicates("date", keep="last"))
        for ts, s in (d.get("ev") or {}).get("splits", {}).items():
            events.append({"symbol": sym, "date": pd.to_datetime(int(ts) + 19800, unit="s").normalize(),
                           "type": "split/bonus", "detail": s.get("splitRatio")})
    idx = {}
    for tk, d in raw.get("indices", {}).items():
        s = pd.Series(d["c"], index=pd.to_datetime(np.array(d["t"], dtype="int64") + 19800, unit="s").normalize())
        idx[tk] = s.dropna()[~s.dropna().index.duplicated(keep="last")]
    return pd.concat(rows, ignore_index=True), pd.DataFrame(events), idx, raw.get("failed", {})


_DIV = re.compile(r"(?:Rs\.?|Re\.?)\s*([\d.]+)", re.I)


def load_nse(path: Path):
    raw = json.load(gzip.open(path, "rt"))
    out, events = [], []
    for sym, rows in raw["prices"].items():
        df = pd.DataFrame([r for r in rows if r[0] != "ERR"],
                          columns=["date", "open", "high", "low", "close", "volume", "prev", "series"])
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        for c in ("open", "high", "low", "close", "prev", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        # per-day factor applied to all EARLIER bars
        fac = pd.Series(1.0, index=df.index)
        prev_close = df["close"].shift(1)
        # 1) splits / bonuses: NSE's API returns unadjusted prices and its
        # corporate-action list is incomplete, so detect them from the price:
        # an overnight drop that matches a standard ratio (1:1 bonus = 1/2,
        # Rs10->Rs2 split = 1/5, ...) within 5%.
        STD = [1/2, 1/3, 1/4, 1/5, 1/10, 2/3, 3/4, 2/5]
        r = df["open"] / prev_close
        for i in df.index[(r < 0.7).fillna(False)]:
            near = [f for f in STD if abs(r.iloc[i] / f - 1) < 0.05]
            if near and not any(sym == d[0] and abs((pd.Timestamp(d[1]) - df.at[i, "date"]).days) <= 10 for d in DEMERGERS):
                fac.iloc[i] *= near[0]
                events.append({"symbol": sym, "date": df.at[i, "date"], "type": "split/bonus (NSE, from price)",
                               "detail": f"factor {near[0]:.4f} (open/prev close {r.iloc[i]:.4f})"})
        # 2) dividends from NSE corporate actions
        ca = raw.get("corp_actions", {}).get(sym)
        if isinstance(ca, list):
            for a in ca:
                subj = str(a.get("subject", ""))
                if "ividend" not in subj or not a.get("exDate"):
                    continue
                amt = sum(float(x) for x in _DIV.findall(subj))
                ex = pd.to_datetime(a["exDate"], format="%d-%b-%Y", errors="coerce")
                if not amt or pd.isna(ex):
                    continue
                pos = df.index[df["date"] >= ex]
                if len(pos) == 0 or pos[0] == 0:
                    continue
                i = pos[0]
                pc = df.at[i - 1, "close"]
                if pc and pc > amt:
                    fac.iloc[i] *= (1 - amt / pc)
        cum = fac[::-1].cumprod()[::-1].shift(-1).fillna(1.0)  # product of factors AFTER each bar
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * cum
        df["symbol"] = sym + ".NS"
        out.append(df[["date", "open", "high", "low", "close", "volume", "symbol"]])
    return pd.concat(out, ignore_index=True), pd.DataFrame(events)


def gaps(df: pd.DataFrame, pct: float = GAP_PCT) -> pd.DataFrame:
    df = df.sort_values(["symbol", "date"])
    pc = df.groupby("symbol")["close"].shift(1)
    g = df.assign(prev_close=pc, gap=df["open"] / pc - 1, ret=df["close"] / pc - 1)
    return g[(g["gap"].abs() > pct) | (g["ret"].abs() > pct)][
        ["symbol", "date", "prev_close", "open", "close", "gap", "ret"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yahoo", required=True)
    ap.add_argument("--nse", required=True)
    ap.add_argument("--out", default=str(HERE / "cache" / "prices_seed.parquet"))
    ap.add_argument("--bench-out", default=str(HERE / "cache" / "benchmarks_seed.parquet"))
    ap.add_argument("--splice-from", default=None, help="previous prices_seed.parquet, for stocks whose Yahoo history was truncated")
    ap.add_argument("--since", default="2015-01-01", help="first date kept in the seed")
    ap.add_argument("--until", default=None, help="last date to keep (drop a partial session bar)")
    ap.add_argument("--report", default=str(HERE / "tools" / "seed_qa_report.md"))
    a = ap.parse_args()
    if a.until is None:
        # keep only sessions whose close has settled (16:30 IST)
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        a.until = (now.normalize() if now.hour * 60 + now.minute >= 990 else now.normalize() - pd.Timedelta(days=1)).tz_localize(None)

    y, y_ev, idx, failed = load_yahoo(Path(a.yahoo).expanduser())
    n, n_ev = load_nse(Path(a.nse).expanduser())
    y = y[~y["symbol"].isin(set(n["symbol"]))]           # NSE wins where Yahoo lacks history
    px = pd.concat([y, n], ignore_index=True)

    # Yahoo sometimes drops a stock's older history (Dec 2026: ICICIPRULI and
    # HEG start in Jul 2026). Splice in the previous seed's bars before the
    # fresh series starts; the corporate-action fixes below then apply to both.
    spliced = []
    if a.splice_from:
        old = pd.read_parquet(a.splice_from)
        old["date"] = pd.to_datetime(old["date"])
        f0 = px.groupby("symbol")["date"].min()
        o0 = old.groupby("symbol")["date"].min()
        for sym in f0.index.intersection(o0.index):
            if (f0[sym] - o0[sym]).days > 30:
                add = old[(old["symbol"] == sym) & (old["date"] < f0[sym])][["date", "open", "high", "low", "close", "volume", "symbol"]]
                px = pd.concat([px, add], ignore_index=True)
                spliced.append(f"{sym[:-3]}: previous seed {add['date'].min().date()} to {add['date'].max().date()}, fresh Yahoo from {f0[sym].date()}")

    px = px.sort_values(["symbol", "date"]).reset_index(drop=True)
    px = px[px["date"] <= pd.Timestamp(a.until)]
    adj_rows = []

    # (a) one-day spikes: a bar ~2x or ~0.5x away from BOTH neighbours is a bad
    # tick (e.g. INDIAMART's 2019/2020 Muhurat-session bars); drop it.
    pc = px.groupby("symbol")["close"].shift(1)
    nc = px.groupby("symbol")["close"].shift(-1)
    spike = ((px["close"] / pc > 1.8) & (px["close"] / nc > 1.8)) | ((px["close"] / pc < 0.55) & (px["close"] / nc < 0.55))
    for _, r in px[spike].iterrows():
        adj_rows.append({"symbol": r["symbol"][:-3], "ex_date": r["date"].date(), "factor": np.nan,
                         "type": "bad bar dropped", "note": f"close {r['close']:.2f} vs neighbours"})
    px = px[~spike].reset_index(drop=True)

    def scale_before(sym_ns, ex_date, factor):
        m = (px["symbol"] == sym_ns) & (px["date"] < ex_date)
        for c in ("open", "high", "low", "close"):
            px.loc[m, c] *= factor

    def ex_factor(g, i):
        """Parent value on the ex-date as a fraction of the previous close: the
        ex-date open, unless the open is a bad tick (>5% from the close)."""
        prev, o, c = g.at[i - 1, "close"], g.at[i, "open"], g.at[i, "close"]
        return float(o / prev) if abs(o / c - 1) < 0.05 else float(c / prev)

    # (b) demergers (Yahoo leaves the parent un-adjusted, or adjusts it on the
    # wrong day): back-adjust at the biggest down-move within +-10 days.
    demerger_keys = set()
    for sym, ex, note in DEMERGERS:
        g = px[px["symbol"] == sym + ".NS"].reset_index()
        if len(g) < 2:
            continue
        ex_ts = pd.Timestamp(ex)
        g["r"] = g["close"] / g["close"].shift(1)
        win = g[(g["date"] >= ex_ts - pd.Timedelta(days=10)) & (g["date"] <= ex_ts + pd.Timedelta(days=10))].dropna(subset=["r"])
        if win.empty:
            continue
        i = win["r"].idxmin()
        f = ex_factor(g, i)
        demerger_keys.add((sym, g.at[i, "date"]))
        if not (0.2 < f < 0.97):
            adj_rows.append({"symbol": sym, "ex_date": g.at[i, "date"].date(), "factor": np.nan, "type": "demerger",
                             "note": note + f" (no gap: Yahoo already adjusted; ex-day ratio {f:.3f})"})
            continue
        scale_before(sym + ".NS", g.at[i, "date"], f)
        adj_rows.append({"symbol": sym, "ex_date": g.at[i, "date"].date(), "factor": round(f, 6), "type": "demerger", "note": note})

    # (c) bonuses / splits Yahoo put on the wrong date: an overnight move whose
    # open AND close both sit within 6% of a standard ratio. 4/5 and 3/4 look
    # like 20%/25% lower circuits, so they only count on the first session of
    # a year, where Yahoo's stale pre-January history produces this artefact.
    STD = [1/2, 1/3, 1/4, 1/5, 1/10, 2/3]
    STD_JAN1 = STD + [4/5, 3/4]
    first_of_year = px.groupby(["symbol", px["date"].dt.year])["date"].transform("min") == px["date"]
    pc = px.groupby("symbol")["close"].shift(1)
    cand = px[((px["open"] / pc) < 0.85) & ((px["close"] / pc) < 0.85)]
    for i, r in cand.iterrows():
        ro, rc = r["open"] / pc[i], r["close"] / pc[i]
        near = [f for f in (STD_JAN1 if first_of_year[i] else STD) if abs(ro / f - 1) < 0.06 and abs(rc / f - 1) < 0.06]
        sym = r["symbol"][:-3]
        if not near or (sym, r["date"]) in demerger_keys:
            continue
        scale_before(r["symbol"], r["date"], near[0])
        adj_rows.append({"symbol": sym, "ex_date": r["date"].date(), "factor": round(near[0], 6),
                         "type": "bonus/split missing in Yahoo",
                         "note": f"open/prev {ro:.3f}, close/prev {rc:.3f}"})

    # (d) one-off fixes found in the QA review
    for sym, ex, note in MANUAL_FIXES:
        g = px[px["symbol"] == sym + ".NS"].reset_index()
        i = g.index[g["date"] == pd.Timestamp(ex)]
        if len(i) and i[0] > 0:
            f = ex_factor(g, i[0])
            scale_before(sym + ".NS", pd.Timestamp(ex), f)
            adj_rows.append({"symbol": sym, "ex_date": pd.Timestamp(ex).date(), "factor": round(f, 6),
                             "type": "manual fix", "note": note})

    adj = pd.DataFrame(adj_rows)
    # only Yahoo-sourced price factors need re-applying to future top-ups
    keep = adj.dropna(subset=["factor"])
    keep = keep[~keep["symbol"].isin(set(n["symbol"].str[:-3]))]
    keep[["symbol", "ex_date", "factor", "type", "note"]].to_csv(HIST / "corporate_action_adjustments.csv", index=False)

    px["volume"] = px["volume"].astype("int64")
    for c in ("open", "high", "low", "close"):
        px[c] = px[c].astype("float32")   # same dtype as the previous seed; ~7 significant digits
    # From 2015 (a 2016 start still gets its 12-month warm-up). zstd level 19
    # keeps the file under 25 MB.
    px = px[px["date"] >= pd.Timestamp(a.since)]
    px = px[["date", "open", "high", "low", "close", "volume", "symbol"]]
    px.to_parquet(a.out, index=False, compression="zstd", compression_level=19)

    b = pd.concat([pd.DataFrame({"date": s.index, "ticker": tk, "close": s.values}) for tk, s in idx.items()])
    b = b[b["date"] <= pd.Timestamp(a.until)]
    b.to_parquet(a.bench_out, index=False)

    # ---- QA report
    ev = pd.concat([y_ev, n_ev], ignore_index=True).sort_values(["date", "symbol"]) if len(y_ev) or len(n_ev) else pd.DataFrame()
    left = gaps(px)
    lines = ["# Price seed QA report", "",
             f"- Symbols: {px['symbol'].nunique()} ({y['symbol'].nunique()} Yahoo, {n['symbol'].nunique()} NSE)",
             f"- Rows: {len(px):,}; dates {px['date'].min().date()} to {px['date'].max().date()}",
             f"- Yahoo returned no data for: {', '.join(sorted(failed)) or 'none'} (prices from NSE)",
             f"- History spliced from the previous seed (Yahoo truncated it): {'; '.join(spliced) or 'none'}", "",
             "## Splits and bonuses in the data", "", ev.to_markdown(index=False) if len(ev) else "none", "",
             "## Corporate-action and data fixes applied", "", adj.to_markdown(index=False) if len(adj) else "none", "",
             f"## Remaining daily moves above {GAP_PCT:.0%} (after all adjustments)", "",
             left.round({"prev_close": 2, "open": 2, "close": 2, "gap": 4, "ret": 4}).to_markdown(index=False) if len(left) else "none", ""]
    Path(a.report).write_text("\n".join(lines))
    print("\n".join(lines[:8]))


if __name__ == "__main__":
    main()
