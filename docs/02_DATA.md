# 02 — Data

## Source dataset
- **Name:** `vegetablesSriLanka` (object `vegetables.srilanka`)
- **Authors:** Thiyanga S. Talagala, Thisuri Jayarathne, Priyanga Dilini Talagala (University of Sri Jayewardenepura)
- **Origin:** compiled from Central Bank of Sri Lanka (CBSL) Daily Price Reports
- **Licence:** GPL-3 — cite the package and CBSL in README and report
- **Versions:**
  - CRAN v1.1.0 — ends 2026-03-10
  - **GitHub development version (`thiyangt/vegetablesSriLanka`) — ends 2026-06-12 ← USE THIS (most recent)**
- **Schema (long format):**

| Column | Type | Notes |
|---|---|---|
| `Date` | date | daily, starts 2016-08-01 |
| `Item` | str | vegetable name (e.g. Beans, Carrot, Tomato, Snake gourd, Potato (Imp)) |
| `Type` | str | `Wholesale` or `Retail` |
| `Market` | str | `Dambulla` or `Pettah` |
| `Price` | float | Rs./kg, may contain NA |

## Getting the file (one-time, manual)
The student downloads `data/vegetables.srilanka.rda` (verify the exact filename in the repo's `data/`
folder) from GitHub and places it at `data/raw/vegetables.srilanka.rda`. Commit it (small file).
Record its SHA-256 in `data/raw/SOURCE.md` together with the download date and commit hash of the source repo.

## Loading (Python, no R)
```python
import pyreadr
res = pyreadr.read_r("data/raw/vegetables.srilanka.rda")   # dict: {object_name: DataFrame}
df = next(iter(res.values()))
```
Normalise: `Date` → `datetime64`, strip whitespace in strings, `Price` → float.
Write `data/interim/prices_long.parquet`.

## First inspection (task T2) — produce `reports/data_profile.md`
- Full list of `Item` values with: first/last date, % missing per (Item, Type, Market), number of trading days.
- Which weekdays appear (expect market-closed Sundays/holidays and gaps).
- Price distribution per item (min/median/max), obvious data-entry outliers (e.g. ×10 jumps that revert next day).
- Plot of Dambulla wholesale price for every candidate item (one PNG per item).

## Cleaning rules
1. Filter to `Market == "Dambulla" & Type == "Wholesale"` for targets; keep Pettah wholesale and
   Dambulla retail as feature sources.
2. Choose the final 4–6 vegetables: local produce only, ≥ 85% non-missing trading days in 2019–2026.
   Write the choice and reason to `reports/DECISIONS.md`.
3. **Trading-day index:** build one row per date on which the Dambulla report has *any* price.
   Do NOT invent calendar days. All horizons and rolling windows are counted in trading days.
4. Missing price for an item on a trading day: forward-fill at most **2** trading days and set
   `is_imputed = 1`; longer gaps stay NA (EBM handles NA natively; baselines get median-imputed
   with a missing-indicator column — fitted on training data only).
5. Outliers: flag a value as a probable data-entry error if it is > 3× both the previous and next
   values (or < 1/3 of both). Replace with NA and log each case to `reports/outliers_fixed.csv`.
   Do not remove genuine spikes — real spikes persist for several days.
6. Never drop the 2022 crisis period: it is real price behaviour. Inflation is handled by the
   ratio-to-trailing-median target design (`docs/03`).

Output: `data/interim/prices_clean.parquet` (columns: date, item, price_dmb_wh, price_pet_wh,
price_dmb_rt, is_imputed…).

## Time splits (fixed in `config.yaml`)

| Block | Dates | Purpose |
|---|---|---|
| Train | 2016-08-01 → 2025-05-31 | fit models; walk-forward CV inside for tuning |
| Calibration | 2025-06-01 → 2025-11-30 | conformal calibration + decision-threshold selection |
| **Test** | **2025-12-01 → 2026-06-12** | final, touched once; most recent data, includes Cyclone Ditwah aftermath |

- **Embargo:** drop the last `h` trading days of Train and of Calibration (their labels look into
  the next block).
- All reported Test numbers come from the protocol above (fit on Train, calibrate on Calibration).
  The deployed model may optionally be refit on Train+Calibration with the same hyperparameters, but
  the report must still quote the protocol numbers, and the refit must be logged as a separate MLflow run.

## Optional weather data (gated: `features.use_weather: false` by default)
Only enable after the student confirms with the lecturer that a one-time historical download is allowed.

- Source: Open-Meteo Historical Weather (archive) API, CC BY 4.0, no key.
- Script `src/data/weather.py --download` runs ONCE, writes `data/external/weather_daily.csv`, which is committed.
  The pipeline, CI and app only ever read the CSV.
- Daily variables: `precipitation_sum`, `temperature_2m_mean`, `temperature_2m_max`.
- Growing-area points (approximate coordinates):

| Area | Lat | Lon | Relevant items |
|---|---|---|---|
| Nuwara Eliya | 6.9497 | 80.7891 | Beans, Carrot, Cabbage, Leeks |
| Welimada | 6.9033 | 80.9131 | Beans, Carrot, Potato |
| Bandarawela | 6.8259 | 80.9982 | Beans, Carrot |
| Jaffna | 9.6615 | 80.0255 | Green chilli, Tomato, Onion |
| Puttalam | 8.0362 | 79.8283 | Cabbage, Green chilli |
| Embilipitiya | 6.3439 | 80.8489 | Brinjal, Tomato |
| Dambulla | 7.8742 | 80.6511 | Tomato, Pumpkin, Brinjal |

Example request (used once, inside the download script only):
`https://archive-api.open-meteo.com/v1/archive?latitude=6.9497&longitude=80.7891&start_date=2016-07-01&end_date=2026-06-12&daily=precipitation_sum,temperature_2m_mean,temperature_2m_max&timezone=Asia%2FColombo`

## Data documentation deliverables
- `data/raw/SOURCE.md` (provenance + hash), `reports/data_profile.md`, `reports/DECISIONS.md`,
  `reports/outliers_fixed.csv`, dataset section of `reports/model_card.md`.
