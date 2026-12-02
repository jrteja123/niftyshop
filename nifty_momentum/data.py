"""
data.py — Universe, price, and benchmark loaders for the Nifty Momentum app.

Caching strategy on Streamlit Cloud:
    - A seed parquet (cache/prices_seed.parquet) ships with the repo.
    - On first request, we load the seed into memory (st.cache_data).
    - If the user's end_date extends past the seed's last date, we fetch
      the delta from yfinance for symbols that need it.
    - All updates stay in the in-memory cache; we never rely on disk writes
      persisting across container restarts.

This keeps the user experience snappy on Cloud (instant first load from seed)
while still allowing the app to pull fresh data when requested.
"""

from __future__ import annotations

from pathlib import Path
import time
import warnings
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

# Resolve paths against this file's directory, NOT the current working
# directory. Streamlit Cloud (and any caller that launches the app from a
# different cwd) would otherwise miss the universes/ and cache/ folders.
_HERE = Path(__file__).resolve().parent
UNIVERSE_DIR = _HERE / "universes"
CACHE_DIR = _HERE / "cache"
PRICES_SEED = CACHE_DIR / "prices_seed.parquet"
BENCHMARKS_SEED = CACHE_DIR / "benchmarks_seed.parquet"

# Universe -> (CSV filename, yfinance benchmark ticker, fallback ticker)
UNIVERSE_CONFIG = {
    "Nifty 50":  ("ind_nifty50list.csv",  "^NSEI",      "^NSEI"),
    "Nifty 200": ("ind_nifty200list.csv", "^CRSLDX200", "^NSEI"),
    "Nifty 500": ("ind_nifty500list.csv", "^CRSLDX",    "^NSEI"),
}


# ---------------------------------------------------------------------------
# UNIVERSE
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# yfinance end-date handling
# ---------------------------------------------------------------------------
# yfinance treats `end` as EXCLUSIVE, so passing the end date as-is never
# downloads that day's bar. We pass end + 1 day, except that today's bar is
# only requested after the NSE close has settled (16:30 IST); before that a
# partial intraday bar would be saved to the seed as if it were the close.
_IST = __import__("zoneinfo").ZoneInfo("Asia/Kolkata")
_CLOSE_SETTLED = __import__("datetime").time(16, 30)


def _last_settled_session(end) -> pd.Timestamp:
    """Latest date whose daily bar can be complete, given `end` and the IST clock."""
    return pd.Timestamp(_yf_end(end)) - pd.Timedelta(days=1)


# Symbols whose last download attempt returned nothing new (Yahoo hasn't
# published the bar yet, or the symbol is delisted / a placeholder). Kept in
# process memory so repeated runs don't re-download the same empty gap.
# sym -> (target_date, unix_time_of_attempt)
_FETCH_MISSES: dict = {}
_MISS_TTL_SEC = 60 * 60  # retry after an hour (Yahoo usually catches up)


HISTORY_DIR = UNIVERSE_DIR / "history"
DELISTED_CSV = HISTORY_DIR / "delisted.csv"
CORP_ADJ_CSV = HISTORY_DIR / "corporate_action_adjustments.csv"


def _csv_or_empty(path: Path, cols: list[str]) -> pd.DataFrame:
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)
    except Exception:
        return pd.DataFrame(columns=cols)


def frozen_symbols() -> set[str]:
    """yf symbols whose seed history comes from NSE (delisted, merged, or
    missing on Yahoo). They are never topped up from Yahoo: Yahoo has no
    history for them, or would splice a different listing onto the series."""
    df = _csv_or_empty(DELISTED_CSV, ["symbol"])
    return {str(s).strip() + ".NS" for s in df["symbol"]}


def apply_corporate_adjustments(df: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust prices for demergers, which Yahoo does not adjust.

    corporate_action_adjustments.csv has one row per event: symbol, ex_date,
    factor (parent's ex-date value as a fraction of the previous close).
    Bars before ex_date are multiplied by factor, so a holder's return across
    the ex-date includes the value of the spun-off shares (as NSE's total
    return indices do). Applied to every fresh Yahoo download BEFORE it is
    merged into the seed, so top-ups can't reintroduce the artificial gap."""
    adj = _csv_or_empty(CORP_ADJ_CSV, ["symbol", "ex_date", "factor"])
    if adj.empty or df is None or df.empty:
        return df
    df = df.copy()
    for _, r in adj.iterrows():
        sym = str(r["symbol"]).strip() + ".NS"
        ex, f = pd.Timestamp(r["ex_date"]), float(r["factor"])
        g = df[df["symbol"] == sym].sort_values("date")
        before, after = g[g["date"] < ex], g[g["date"] >= ex]
        if before.empty or after.empty:
            continue
        # Only if the fresh data still shows the jump: if Yahoo has since
        # adjusted the event itself, re-applying would create a fake gap.
        jump = float(after["close"].iloc[0] / before["close"].iloc[-1])
        if abs(jump / f - 1) > 0.15:
            continue
        m = (df["symbol"] == sym) & (df["date"] < ex)
        for c in ("open", "high", "low", "close"):
            df.loc[m, c] = df.loc[m, c] * f
    return df


def _recently_missed(sym: str, target: pd.Timestamp) -> bool:
    hit = _FETCH_MISSES.get(sym)
    return bool(hit and hit[0] >= target and (__import__("time").time() - hit[1]) < _MISS_TTL_SEC)


def _yf_end(end) -> str:
    now_ist = pd.Timestamp.now(tz=_IST)
    today_ist = now_ist.tz_localize(None).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if end_ts >= today_ist:
        end_ts = today_ist if now_ist.time() >= _CLOSE_SETTLED else today_ist - pd.Timedelta(days=1)
    return (end_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def load_universe(universe_name: str) -> pd.DataFrame:
    """Read the constituent CSV for a named index. Returns symbol + sector.

    The cache key includes the file's modification time and size, so an
    updated CSV (e.g. after an NSE index review) is picked up without a
    manual cache clear or app reboot.
    """
    cfg = UNIVERSE_CONFIG.get(universe_name)
    if cfg is None:
        raise ValueError(f"Unknown universe: {universe_name}")
    csv_path = UNIVERSE_DIR / cfg[0]
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} missing. The app needs constituent CSVs in {UNIVERSE_DIR}/"
        )
    st_ = csv_path.stat()
    return _load_universe_cached(str(csv_path), st_.st_mtime, st_.st_size)


@st.cache_data(show_spinner=False)
def _load_universe_cached(csv_path: str, mtime: float, size: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["yf_symbol"] = df["Symbol"].astype(str).str.strip() + ".NS"
    df = df.rename(columns={"Industry": "sector"})
    return df[["yf_symbol", "sector"]]


def get_benchmark_ticker(universe_name: str) -> tuple[str, str]:
    """Return (primary, fallback) benchmark tickers for the universe."""
    cfg = UNIVERSE_CONFIG[universe_name]
    return cfg[1], cfg[2]


# ---------------------------------------------------------------------------
# PRICES — seed-first strategy
# ---------------------------------------------------------------------------

def load_price_seed() -> pd.DataFrame:
    """Load the bundled price seed parquet. Returns empty DataFrame if absent.
    Cached per file modification time, so a newly committed seed is used."""
    mtime = PRICES_SEED.stat().st_mtime if PRICES_SEED.exists() else 0.0
    return _load_price_seed_cached(str(PRICES_SEED), mtime)


@st.cache_data(show_spinner=False)
def _load_price_seed_cached(seed_path: str, mtime: float) -> pd.DataFrame:
    PRICES_SEED_ = Path(seed_path)
    if PRICES_SEED_.exists():
        df = pd.read_parquet(PRICES_SEED_)
        df["date"] = pd.to_datetime(df["date"])
        for c in ("open", "high", "low", "close", "volume"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df.dropna(subset=["close", "open"])
    return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "symbol"])


load_price_seed.clear = _load_price_seed_cached.clear  # used after persisting new data


def _normalize_date_column(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance returns the date as index, sometimes named oddly. Normalize."""
    df = df.reset_index()
    df.columns = [c.lower() if not isinstance(c, tuple) else c[0].lower() for c in df.columns]
    if "date" not in df.columns:
        for cand in ("index", "datetime", "timestamp"):
            if cand in df.columns:
                df = df.rename(columns={cand: "date"})
                break
    return df


def fetch_delta_prices(
    symbols: list[str],
    start: str,
    end: str,
    progress_callback=None,
) -> pd.DataFrame:
    """
    Download OHLCV for the given symbols + date range from yfinance.
    Used when seed doesn't cover the requested window.

    progress_callback(done, total, message) is called per chunk.

    Resilience:
      - chunked at 25 symbols per call (smaller = less throttle pressure)
      - retries each chunk up to 3 times with exponential backoff
      - tracks failed symbols and re-attempts at the end individually
    """
    import yfinance as yf

    out_frames: list[pd.DataFrame] = []
    failed_symbols: list[str] = []
    chunk_size = 25
    n_chunks = (len(symbols) - 1) // chunk_size + 1
    max_retries = 3

    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i:i + chunk_size]
        chunk_idx = i // chunk_size + 1
        if progress_callback:
            progress_callback(chunk_idx, n_chunks,
                              f"downloading chunk {chunk_idx}/{n_chunks}")

        chunk_succeeded = False
        for attempt in range(max_retries):
            try:
                df = yf.download(
                    chunk, start=start, end=_yf_end(end),
                    group_by="ticker", auto_adjust=True,
                    progress=False, threads=True,
                )
                if df is None or df.empty:
                    raise ValueError("empty response")

                # Extract per-symbol frames
                got_count = 0
                for sym in chunk:
                    if sym not in df.columns.get_level_values(0):
                        continue
                    sub = df[sym].copy()
                    sub = sub.reset_index()
                    sub.columns = [str(c).lower() for c in sub.columns]
                    if "date" not in sub.columns:
                        for cand in ("index", "datetime", "timestamp"):
                            if cand in sub.columns:
                                sub = sub.rename(columns={cand: "date"})
                                break
                    if "close" not in sub.columns:
                        continue
                    sub = sub.dropna(subset=["close"])
                    if sub.empty:
                        continue
                    sub["symbol"] = sym
                    out_frames.append(sub)
                    got_count += 1
                chunk_succeeded = True
                if got_count < len(chunk) * 0.5:
                    print(f"[data] chunk {chunk_idx}: only {got_count}/{len(chunk)} symbols got data")
                break
            except Exception as e:
                wait = 2 ** attempt
                print(f"[data] chunk {chunk_idx} attempt {attempt + 1} failed: {e}. "
                      f"Waiting {wait}s...")
                time.sleep(wait)

        if not chunk_succeeded:
            failed_symbols.extend(chunk)
            print(f"[data] chunk {chunk_idx} permanently failed")

        time.sleep(0.8)  # be polite to yfinance between chunks

    # Final retry pass: try failed symbols one at a time
    if failed_symbols:
        print(f"[data] retrying {len(failed_symbols)} failed symbols individually...")
        for j, sym in enumerate(failed_symbols):
            if progress_callback:
                progress_callback(
                    n_chunks, n_chunks,
                    f"retry {j + 1}/{len(failed_symbols)}: {sym}"
                )
            try:
                df = yf.download(sym, start=start, end=_yf_end(end),
                                 auto_adjust=True, progress=False)
                if df is None or df.empty:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0] for c in df.columns]
                df = df.reset_index()
                df.columns = [str(c).lower() for c in df.columns]
                if "date" not in df.columns:
                    for cand in ("index", "datetime", "timestamp"):
                        if cand in df.columns:
                            df = df.rename(columns={cand: "date"})
                            break
                if "close" not in df.columns:
                    continue
                df = df.dropna(subset=["close"])
                if df.empty:
                    continue
                df["symbol"] = sym
                out_frames.append(df)
            except Exception as e:
                print(f"[data] {sym} final retry failed: {e}")
            time.sleep(0.3)

    if not out_frames:
        return pd.DataFrame()

    out = pd.concat(out_frames, ignore_index=True)
    out = out.dropna(subset=["close"])
    print(f"[data] total: {out['symbol'].nunique()} symbols, {len(out):,} rows")
    return out



# ---------------------------------------------------------------------------
# Provisional bar for the latest session
# ---------------------------------------------------------------------------
# Yahoo often leaves the latest daily close EMPTY for many hours after NSE
# closes (on 30-Nov-2026 it was still empty after midnight), and yfinance
# drops that row. For a month-end signal traded at the next open, waiting is
# not an option, so we build the missing day's bar from Yahoo's 5-minute data,
# which is complete right after the close. These bars are NOT saved to the
# seed: once Yahoo publishes the official close, it replaces them.
_PROVISIONAL: dict = {}          # {"day": Timestamp, "time": float, "df": DataFrame}
_PROVISIONAL_TTL_SEC = 30 * 60


def fetch_provisional_bars(symbols: list[str], day: pd.Timestamp) -> pd.DataFrame:
    """Daily OHLCV for `day` built from 5-minute bars (complete sessions only)."""
    import time as _time
    import yfinance as yf
    cached = _PROVISIONAL.get("df")
    if (cached is not None and _PROVISIONAL.get("day") == day
            and _time.time() - _PROVISIONAL.get("time", 0) < _PROVISIONAL_TTL_SEC):
        have_syms = set(cached["symbol"]) | set(_PROVISIONAL.get("tried", ()))
        if set(symbols) <= have_syms:
            return cached[cached["symbol"].isin(symbols)]
    rows = []
    for i in range(0, len(symbols), 50):
        chunk = symbols[i:i + 50]
        try:
            raw = yf.download(chunk, start=day.strftime("%Y-%m-%d"),
                              end=(day + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                              interval="5m", group_by="ticker", auto_adjust=False,
                              progress=False, threads=True)
        except Exception as e:
            print(f"[data] provisional fetch failed: {e}")
            continue
        if raw is None or raw.empty:
            continue
        for sym in chunk:
            try:
                d = raw[sym] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue
            d = d.dropna(subset=["Close"])
            if d.empty:
                continue
            idx = d.index.tz_convert("Asia/Kolkata") if d.index.tz is not None else d.index
            d = d[idx.normalize().tz_localize(None) == day] if d.index.tz is not None else d
            if len(d) < 60:   # incomplete session (a full NSE day has 75 bars)
                continue
            rows.append({"date": day, "open": float(d["Open"].iloc[0]),
                         "high": float(d["High"].max()), "low": float(d["Low"].min()),
                         "close": float(d["Close"].iloc[-1]),
                         "volume": float(d["Volume"].sum()), "symbol": sym})
    out = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "symbol"])
    prev = _PROVISIONAL.get("df") if _PROVISIONAL.get("day") == day else None
    if prev is not None:
        out = pd.concat([prev[~prev["symbol"].isin(out["symbol"])], out], ignore_index=True)
    _PROVISIONAL.update({"day": day, "time": _time.time(), "df": out,
                         "tried": set(_PROVISIONAL.get("tried", ())) | set(symbols)
                         if _PROVISIONAL.get("day") == day else set(symbols)})
    return out[out["symbol"].isin(symbols)]



# How much history to re-download whenever a stock is topped up. Must cover
# the momentum lookback (252 trading days ~ 365 calendar days) plus the
# 20-day filters, with margin.
REFRESH_DAYS = 400


def merge_with_readjustment(seed: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """Merge freshly downloaded bars into the seed, keeping each symbol's
    price series on ONE adjustment basis.

    For every symbol in `fresh`:
      * rows inside the fresh window are replaced by the fresh rows;
      * older rows are rescaled by fresh/old close measured where the two
        overlap (median of the first 5 common dates), so dividends, splits
        and bonuses since the seed was built don't create artificial jumps.
        For split-like factors (< 0.8 or > 1.25) volume is scaled inversely,
        as yfinance does.
    """
    if seed is None or seed.empty:
        return fresh.drop_duplicates(subset=["date", "symbol"], keep="last").reset_index(drop=True)
    cols = ["date", "open", "high", "low", "close", "volume", "symbol"]
    fresh = fresh[cols].drop_duplicates(subset=["date", "symbol"], keep="last")
    touched = set(fresh["symbol"])
    keep = seed[~seed["symbol"].isin(touched)]
    parts = [keep]
    for sym, f in fresh.groupby("symbol"):
        old = seed[seed["symbol"] == sym]
        if old.empty:
            parts.append(f)
            continue
        f_start = f["date"].min()
        common = old.merge(f[["date", "close"]], on="date", suffixes=("", "_new"))
        common = common[(common["close"] > 0) & (common["close_new"] > 0)].sort_values("date")
        before = old[old["date"] < f_start].copy()
        if not common.empty and not before.empty:
            ratio = float((common["close_new"] / common["close"]).head(5).median())
            if abs(ratio - 1) > 0.0005:
                for c in ("open", "high", "low", "close"):
                    before[c] = before[c] * ratio
                if ratio < 0.8 or ratio > 1.25:
                    before["volume"] = before["volume"] / ratio
        parts.append(before)
        parts.append(f)
    out = pd.concat(parts, ignore_index=True)
    return out[cols].sort_values(["symbol", "date"]).reset_index(drop=True)


def get_prices(
    symbols: list[str],
    start: str,
    end: str,
    progress_callback=None,
    use_seed_only: bool = False,
) -> pd.DataFrame:
    """
    Resolve prices for symbols and date range.

    Strategy (incremental, per-symbol):
      1. Load the seed.
      2. For each requested symbol, find its latest cached date.
      3. Symbols whose latest date >= end_date are FULLY satisfied — skip.
      4. Symbols whose latest date < end_date need a gap-fill (fetch only the
         missing tail for THAT symbol).
      5. After fetch, persist the merged data back to the seed parquet so the
         next run benefits from the new data.

    With use_seed_only=True, step 4 is skipped entirely.
    """
    seed = load_price_seed()
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    have = seed[seed["symbol"].isin(symbols)] if not seed.empty else seed.iloc[:0]

    # Per-symbol latest cached date
    if not have.empty:
        latest_per_symbol = have.groupby("symbol")["date"].max().to_dict()
    else:
        latest_per_symbol = {}

    # Partition symbols: which need updating, which are current
    # Key insight: skip the fetch if the gap contains no NSE trading days.
    # We approximate trading days as business days (Mon-Fri). This will
    # occasionally trigger an unnecessary fetch on Indian market holidays
    # that fall on weekdays — minor cost, much simpler than full holiday calendar.
    symbols_to_fetch: dict[str, str] = {}    # symbol -> per-symbol fetch_start (ISO)
    # Only ask for bars that can exist: today's bar only after the close has
    # settled (see _yf_end). Otherwise every run during market hours, or
    # before Yahoo publishes the close, would re-download the same empty gap.
    settled_ts = min(end_ts, _last_settled_session(end))
    frozen = frozen_symbols()
    for sym in symbols:
        last = latest_per_symbol.get(sym)
        if sym in frozen or _recently_missed(sym, settled_ts):
            continue
        if last is None:
            # Never cached -> need full range from start
            if not use_seed_only:
                symbols_to_fetch[sym] = start
            continue

        if last >= settled_ts:
            continue  # already covers every bar that can exist

        # Count business days strictly between last_date and end_date.
        # If there are no business days in that gap, the symbol is effectively
        # up-to-date — NSE was closed.
        gap_start = (last + pd.Timedelta(days=1)).normalize()
        gap_end = settled_ts.normalize()
        if gap_start > gap_end:
            continue
        # bdate_range is inclusive on both ends; counts Mon-Fri
        n_business_days = len(pd.bdate_range(start=gap_start, end=gap_end))
        if n_business_days == 0:
            continue  # nothing to fetch — gap is just weekend(s)

        if not use_seed_only:
            symbols_to_fetch[sym] = gap_start.strftime("%Y-%m-%d")

    if symbols_to_fetch:
        n_to_fetch = len(symbols_to_fetch)
        n_current = len(symbols) - n_to_fetch
        if progress_callback:
            progress_callback(0, 1,
                              f"{n_current} symbols up to date, "
                              f"fetching gaps for {n_to_fetch}...")
        print(f"[data] {n_current}/{len(symbols)} symbols current; "
              f"fetching gaps for {n_to_fetch}")

        # If there are multiple distinct fetch starts among stale symbols,
        # consolidate by using the EARLIEST start across all of them.
        # We download a slightly wider window for some symbols (cheap) so
        # everything goes through ONE batched fetch instead of N separate ones.
        # Drop-duplicates at merge time handles any overlap with seed.
        # Two batches: symbols that only need a recent gap, and symbols never
        # cached (need full history). Mixing them made ONE uncached symbol
        # (e.g. a placeholder or delisted ticker) force a multi-year download
        # of every symbol on every run.
        gap_group = {k: v for k, v in symbols_to_fetch.items() if k in latest_per_symbol}
        new_group = [k for k in symbols_to_fetch if k not in latest_per_symbol]

        delta_frames = []
        # Re-download a full momentum window (not just the missing days):
        # Yahoo re-adjusts ALL past prices after every dividend, split or
        # bonus, so appending only new days to old, differently-adjusted
        # history corrupts the 12-month momentum ratio.
        gap_fetch_start = None
        if gap_group:
            gap_fetch_start = (pd.Timestamp(min(gap_group.values()))
                               - pd.Timedelta(days=REFRESH_DAYS)).strftime("%Y-%m-%d")
        for group_syms, group_start in (
            (list(gap_group), gap_fetch_start),
            (new_group, start if new_group else None),
        ):
            if not group_syms or pd.Timestamp(group_start) > end_ts:
                continue
            print(f"[data] fetch: {len(group_syms)} symbols from {group_start} to {end}")
            d = fetch_delta_prices(group_syms, group_start, end, progress_callback)
            got_new = set()
            if not d.empty:
                delta_frames.append(d)
                for sym_, mx in d.groupby("symbol")["date"].max().items():
                    if latest_per_symbol.get(sym_) is None or mx > latest_per_symbol[sym_]:
                        got_new.add(sym_)
            now_ = __import__("time").time()
            for sym_ in group_syms:
                if sym_ not in got_new:
                    _FETCH_MISSES[sym_] = (settled_ts, now_)

        if delta_frames:
            delta = apply_corporate_adjustments(pd.concat(delta_frames, ignore_index=True))
            # Merge into seed and persist
            full_seed = seed if not seed.empty else pd.DataFrame(
                columns=["date", "open", "high", "low", "close", "volume", "symbol"]
            )
            combined_seed = merge_with_readjustment(full_seed, delta)
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                combined_seed.to_parquet(PRICES_SEED)
                print(f"[data] updated seed: {len(combined_seed):,} rows, "
                      f"{combined_seed['symbol'].nunique()} symbols")
                # Bust the @st.cache_data so subsequent calls see the updated seed
                load_price_seed.clear()
            except Exception as e:
                print(f"[data] could not persist seed update: {e}")

            # Use the combined data going forward in this run
            have = combined_seed[combined_seed["symbol"].isin(symbols)]

    # Latest session still missing (Yahoo hasn't published the daily close):
    # fill it in memory from 5-minute data so month-end signals are usable.
    provisional_day = None
    if not use_seed_only and not have.empty and settled_ts.weekday() < 5:
        latest_now = have.groupby("symbol")["date"].max()
        lagging = [s_ for s_, d_ in latest_now.items()
                   if d_ < settled_ts and (settled_ts - d_).days <= 7]
        if lagging:
            prov = fetch_provisional_bars(lagging, settled_ts.normalize())
            if not prov.empty:
                have = pd.concat([have, prov], ignore_index=True)
                provisional_day = settled_ts.normalize()
                print(f"[data] provisional {provisional_day.date()} bars for "
                      f"{prov['symbol'].nunique()}/{len(lagging)} symbols")

    # Return the slice that matches the requested window
    if have.empty:
        return have
    out = have[(have["date"] >= start_ts) & (have["date"] <= end_ts)].copy()
    out.attrs["provisional_date"] = provisional_day
    return out


# ---------------------------------------------------------------------------
# BENCHMARK
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_benchmark_seed() -> pd.DataFrame:
    """Load bundled benchmark seed."""
    if BENCHMARKS_SEED.exists():
        df = pd.read_parquet(BENCHMARKS_SEED)
        df["date"] = pd.to_datetime(df["date"])
        return df
    return pd.DataFrame(columns=["date", "ticker", "close"])


def get_benchmark(
    universe_name: str,
    start: str,
    end: str,
    use_seed_only: bool = False,
) -> tuple[pd.Series, str]:
    """
    Return (close_series, ticker_used) for the universe's benchmark.
    Falls back gracefully if primary ticker has no data.

    When use_seed_only=True, never call yfinance — return whatever the seed has.
    """
    import yfinance as yf
    primary, fallback = get_benchmark_ticker(universe_name)
    seed = load_benchmark_seed()
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    tried = []
    for ticker in (primary, fallback):
        if ticker in tried:
            continue
        tried.append(ticker)

        # Check seed first
        sub = seed[seed["ticker"] == ticker] if not seed.empty else pd.DataFrame()

        if not sub.empty:
            seed_max = sub["date"].max()
            # Seed fully covers — return slice directly
            if seed_max >= end_ts:
                s = sub[(sub["date"] >= start_ts) & (sub["date"] <= end_ts)]
                if not s.empty:
                    print(f"[bench] {ticker}: served from seed ({len(s)} rows)")
                    return s.set_index("date")["close"].sort_index(), ticker

            # Seed has partial data + seed-only mode: return what we have
            if use_seed_only:
                s = sub[(sub["date"] >= start_ts) & (sub["date"] <= end_ts)]
                if not s.empty:
                    print(f"[bench] {ticker}: partial from seed ({len(s)} rows, "
                          f"clamped to {seed_max.date()})")
                    return s.set_index("date")["close"].sort_index(), ticker
                continue

            # Seed has partial data — fetch only the gap
            gap_start = (seed_max + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            print(f"[bench] {ticker}: seed has data through {seed_max.date()}, "
                  f"fetching {gap_start} to {end}")
            fetch_start_str = gap_start
        else:
            # No seed data for this ticker
            if use_seed_only:
                continue
            fetch_start_str = start

        # Need to fetch from yfinance
        try:
            df = yf.download(ticker, start=fetch_start_str, end=_yf_end(end),
                             auto_adjust=True, progress=False)
        except Exception as e:
            print(f"[bench] {ticker} download exception: {e}")
            continue

        if df is None or df.empty:
            # If yfinance failed but we have partial seed data, use that
            if not sub.empty:
                s = sub[(sub["date"] >= start_ts) & (sub["date"] <= end_ts)]
                if not s.empty:
                    print(f"[bench] {ticker}: yfinance empty, using partial seed")
                    return s.set_index("date")["close"].sort_index(), ticker
            print(f"[bench] {ticker}: yfinance returned empty")
            continue

        # Flatten potential MultiIndex columns: ('Close', '^NSEI') -> 'close'
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        df = df.reset_index()
        df.columns = [str(c).lower() for c in df.columns]

        # Normalize the date column name
        if "date" not in df.columns:
            for cand in ("index", "datetime", "timestamp"):
                if cand in df.columns:
                    df = df.rename(columns={cand: "date"})
                    break

        if "date" not in df.columns or "close" not in df.columns or df.empty:
            print(f"[bench] {ticker}: missing date/close cols after normalize. "
                  f"Got: {list(df.columns)}")
            continue

        s = df.set_index("date")["close"].sort_index().dropna()
        if s.empty:
            print(f"[bench] {ticker}: empty after dropna")
            continue

        print(f"[bench] {ticker}: fetched {len(s)} new rows from {fetch_start_str}")

        # Combine fetched delta with existing seed data for this ticker
        if not sub.empty:
            existing_s = sub.set_index("date")["close"].sort_index()
            combined_s = pd.concat([existing_s, s])
            combined_s = combined_s[~combined_s.index.duplicated(keep="last")].sort_index()
        else:
            combined_s = s

        combined_s.name = ticker

        # Persist to seed for next run
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            new_rows = pd.DataFrame({
                "date": combined_s.index,
                "ticker": ticker,
                "close": combined_s.values,
            })
            existing = load_benchmark_seed()
            # Drop old rows for this ticker, then append updated
            if not existing.empty:
                other = existing[existing["ticker"] != ticker]
                merged = pd.concat([other, new_rows], ignore_index=True)
            else:
                merged = new_rows
            merged.to_parquet(BENCHMARKS_SEED)
            print(f"[bench] persisted {len(merged)} total rows to seed")
            load_benchmark_seed.clear()
        except Exception as e:
            print(f"[bench] persist failed: {e}")

        # Return only the requested window
        windowed = combined_s[(combined_s.index >= start_ts) & (combined_s.index <= end_ts)]
        return windowed, ticker

    # Build a more diagnostic error. The common failure mode in seed-only mode
    # is "start_date is after every ticker's seed_max" — tell the user that
    # specifically instead of vaguely "no data".
    if use_seed_only and not seed.empty:
        ticker_maxes = (
            seed[seed["ticker"].isin(tried)]
            .groupby("ticker")["date"].max()
        )
        if not ticker_maxes.empty:
            latest = ticker_maxes.max()
            ticker_lines = "\n  ".join(
                f"{tk}: seed has data through {dt.date()}" for tk, dt in ticker_maxes.items()
            )
            raise RuntimeError(
                f"No benchmark data in your requested window [{start_ts.date()} -> {end_ts.date()}] "
                f"for {universe_name}.\n  {ticker_lines}\n"
                f"Latest seed date across all tried tickers: {latest.date()}.\n"
                f"Fix: pick a Start Date <= {latest.date()}, OR untick 'Use seed only' so the app "
                f"can fetch the missing recent dates from yfinance."
            )

    raise RuntimeError(
        f"No benchmark data fetched for {universe_name}. "
        f"Tried tickers: {tried}. "
        f"{'Seed-only mode: ensure your seed contains one of these tickers.' if use_seed_only else 'yfinance is rate-limiting or the index ticker is broken. Try seed-only mode or wait 5 minutes.'}"
    )


# ---------------------------------------------------------------------------
# TOTAL RETURN INDICES (NSE / niftyindices.com)
# ---------------------------------------------------------------------------
# Yahoo has no data for the Nifty200 Momentum 30 index, and its Nifty 200
# series is a PRICE index (no dividends), while the strategy's stock prices
# are dividend-adjusted. The bundled CSV holds NSE's official Total Return
# Index (dividends reinvested) for both, so comparisons are like-for-like.
TRI_FILE = CACHE_DIR / "benchmarks_tri.csv"
TRI_SERIES = {  # csv column -> NSE index name
    "nifty200_tri": "NIFTY 200",
    "nifty200_momentum30_tri": "NIFTY200 MOMENTUM 30",
}
_TRI_TOPUP = {"time": 0.0}


def _topup_tri_from_nse(df: pd.DataFrame) -> pd.DataFrame:
    """Best effort: append days after the CSV's last date from niftyindices.com.
    Silently does nothing if the site is unreachable (it may block cloud
    servers); the bundled CSV is then used as-is."""
    import time as _time
    if _time.time() - _TRI_TOPUP["time"] < 3600:
        return df
    _TRI_TOPUP["time"] = _time.time()
    last = pd.Timestamp(df["date"].max())
    settled = _last_settled_session(pd.Timestamp.now(tz=_IST).tz_localize(None).normalize())
    if last >= settled:
        return df
    try:
        import requests
        start = (last + pd.Timedelta(days=1)).strftime("%d-%b-%Y")
        end = settled.strftime("%d-%b-%Y")
        frames = []
        for col, name in TRI_SERIES.items():
            cinfo = ("{'name':'%s','startDate':'%s','endDate':'%s','indexName':'%s'}"
                     % (name, start, end, name))
            r = requests.post(
                "https://www.niftyindices.com/BackPage/getTotalReturnIndexString",
                json={"cinfo": cinfo}, timeout=8,
                headers={"User-Agent": "Mozilla/5.0", "Origin": "https://www.niftyindices.com",
                         "Referer": "https://www.niftyindices.com/reports/historical-data"})
            data = r.json()
            if isinstance(data, dict) and "d" in data:
                data = data["d"]
            if isinstance(data, str):
                import json as _json
                data = _json.loads(data)
            rows = [(pd.to_datetime(x["Date"]), float(str(x["TotalReturnsIndex"]).replace(",", "")))
                    for x in data if x.get("TotalReturnsIndex") not in (None, "-", "")]
            if rows:
                frames.append(pd.DataFrame(rows, columns=["date", col]).set_index("date"))
        if len(frames) == len(TRI_SERIES):
            new = pd.concat(frames, axis=1).dropna().reset_index()
            new = new[new["date"] > last]
            if not new.empty:
                df = pd.concat([df, new], ignore_index=True).sort_values("date")
                try:
                    df.to_csv(TRI_FILE, index=False, date_format="%Y-%m-%d")
                except Exception:
                    pass
                print(f"[tri] topped up {len(new)} day(s) from niftyindices.com")
    except Exception as e:
        print(f"[tri] niftyindices top-up skipped: {e}")
    return df


def load_tri_benchmarks(use_seed_only: bool = False) -> pd.DataFrame:
    """Daily TRI levels indexed by date; columns as in TRI_SERIES. Empty if
    the bundled file is missing."""
    if not TRI_FILE.exists():
        return pd.DataFrame()
    df = _load_tri_cached(str(TRI_FILE), TRI_FILE.stat().st_mtime)
    if not use_seed_only:
        df = _topup_tri_from_nse(df.copy())
    return df.set_index("date").sort_index()


@st.cache_data(show_spinner=False)
def _load_tri_cached(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df
