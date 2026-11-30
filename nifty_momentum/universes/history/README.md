# Point-in-time index membership (optional)

Drop a file here named after the universe, e.g. `nifty200_pit.csv`, and the app
will offer **"Point-in-time CSV (official history)"** as the universe option.

Format: one row per member per review date.

```
effective_date,symbol
2016-04-01,RELIANCE
2016-04-01,TCS
...
2016-10-03,RELIANCE
```

- `effective_date`: the first trading day the membership applies (NSE reviews are
  effective from the start of April and October).
- `symbol`: NSE symbol (`.NS` is added automatically).

Source: NSE Indices press releases on index reconstitution, or the monthly
constituent files on niftyindices.com. Prices for stocks that have since left the
Nifty 500 also need to be in the price seed, or those members are silently skipped.
