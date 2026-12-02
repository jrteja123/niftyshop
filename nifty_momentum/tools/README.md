# tools/

Offline scripts used to rebuild the data and the review numbers. The app
doesn't import anything from here.

## build_seed.py: rebuild `cache/prices_seed.parquet` from one fresh download

The 2 Dec 2026 seed was built from one full download of all 513 stocks
(every Nifty 200 member since Sep 2021, plus today's Nifty 500 and the
previous seed's symbols), Jan 2014 to 1 Dec 2026, so every series has the
same adjustment date (no adjustment drift).

Inputs (saved from a browser, because Yahoo and NSE block most scripts):

1. `nifty_prices_raw_YYYYMMDD.json.gz`: Yahoo v8 chart API
   (`/v8/finance/chart/<SYM>.NS?period1=1388534400&interval=1d&events=div,splits&includeAdjustedClose=true`)
   for every symbol, saved as `{"stocks": {SYM: {t, o, h, l, c, v, a, ev}}, "indices": {...}}`.
2. `nifty_prices_nse_delisted_YYYYMMDD.json.gz`: NSE
   `/api/historicalOR/cm/equity` (80-day chunks; the API caps rows per call)
   plus `/api/corporates-corporateActions` for stocks Yahoo has no history for
   (HDFC, MINDTREE, ISEC, TATAMTRDVR, DHANI, GSPL, GUJGASLTD, PEL).

```
pip install tabulate
python tools/build_seed.py --yahoo nifty_prices_raw_20261202.json.gz \
    --nse nifty_prices_nse_delisted_20261202.json.gz \
    --until 2026-12-01 --splice-from prices_seed_previous.parquet
```

What it checks and fixes (see `seed_qa_report.md` for the full list):

- Splits and bonuses Yahoo reports, plus bonuses it placed on the wrong date
  (a 1-January gap at an exact bonus ratio: CGCL, GPIL, MOTILALOFS 2024,
  CONCOR 2025, TRENT 2026).
- Demergers Yahoo didn't adjust (Vedanta, Tata Motors CV, ABFRL, Sanofi, PEL,
  SCI, HEG, GMR), using the parent's ex-date price as a fraction of the
  previous close. Written to `universes/history/corporate_action_adjustments.csv`
  and re-applied by `data.py` to every Yahoo top-up.
- Motherson's 14-Jan-2022 fake +35% jump, INDIAMART's two bad Muhurat bars.
- Stocks whose Yahoo history was truncated (ICICIPRULI, HEG, JBCHEPHARM in
  Dec 2026) keep their earlier bars from the previous seed.
- Lists every remaining daily move above 20% for review. As of 2 Dec 2026
  they are all genuine (Adani Jan 2023, 4 Jun 2024 election day, circuit days).

## run_report.py: headless backtest

Same engine and data path as `app.py`, without Streamlit:

```
python tools/run_report.py --mode pit --start 2021-11-30 --end 2026-11-30 --regime off
```
