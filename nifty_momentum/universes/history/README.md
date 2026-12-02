# Point-in-time index membership

## Files

| File | What it is |
|---|---|
| `nifty200_pit.csv` | Official Nifty 200 membership on every change date since 30 Sep 2021, one row per member per effective date (`effective_date,symbol`). The app uses it by default ("Point-in-time CSV (official history)"). |
| `nifty200_changes.csv` | Audit trail: every Nifty 200 inclusion and exclusion, with the NSE press release it came from and the symbol at the time vs today. |
| `delisted.csv` | Former members whose prices come from NSE, not Yahoo (merged, delisted, or missing on Yahoo). The app never tops these up from Yahoo. |
| `corporate_action_adjustments.csv` | Demerger back-adjustment factors (Yahoo doesn't adjust spin-offs). Re-applied to every Yahoo top-up. |
| `former_members_sectors.csv` | Sectors for stocks no longer in today's Nifty 500 list (used for the 5-per-sector cap). |

## How `nifty200_pit.csv` was built (2 Dec 2026)

1. Started from NSE's official list of 30 Nov 2026 (`../ind_nifty200list.csv`).
2. Went through every NSE Indices press release from Aug 2021 to Nov 2026
   (niftyindices.com/press-release, ~110 notices) and recorded each Nifty 200
   change: 10 semi-annual reviews (effective end-March / end-September) and
   5 ad-hoc changes (GMR demerger Oct 2021, AARTIIND→HONAUT May 2022,
   NMDC/PEL→DELHIVERY/LICI Aug 2022, HDFC→MANKIND Jul 2023, Tata Motors DVR
   exclusion Aug 2024), plus the revocations of Mar 2024 (IREDA out, BSE in)
   and Sep 2024 (IDEA kept, CENTRALBK not added).
3. Walked the list backwards, undoing each change. Every step must exclude a
   stock that is in the index and include one that is not, and the count
   must stay at 200. It does, except Sep 2023 to Aug 2024, when NSE itself
   held 201 securities (Tata Motors ordinary and DVR shares both counted).
4. Symbols are today's NSE symbols (GMRINFRA → GMRAIRPORT, AMARAJABAT → ARE&M,
   ZOMATO → ETERNAL, TATAMOTORS → TMPV). Delisted stocks keep their old symbol.

Not included: spin-offs that NSE adds to every index of the parent for a few
days at zero price (Jio Financial, ITC Hotels, Siemens Energy, ABLBL, Tata
Motors CV, the DUMMYVEDL placeholders). They have no 12-month price history,
so the strategy could never select them.

## After each NSE review

Add the new review: copy the last date's rows, apply the exclusions and
inclusions from the press release, and give them the effective date. Also
replace `../ind_nifty200list.csv` with NSE's new file. If the official CSV is
newer than the history file, the engine uses it from its effective date and
shows a warning.
