# Data card — Sri Lanka vegetable prices (Dambulla / Pettah), 2016–2026

## Summary
Daily wholesale and retail vegetable prices from two Sri Lankan markets (Dambulla and Pettah),
used here to forecast 1-week-ahead price spikes at the Dambulla wholesale market.

## Source and credit (this data is not my own work)
- **Dataset:** `vegetablesSriLanka` (R object `vegetables.srilanka`) by **Thiyanga S. Talagala,
  Thisuri Jayarathne and Priyanga Dilini Talagala**, University of Sri Jayewardenepura.
- **Primary source to cite and download from:** https://github.com/thiyangt/vegetablesSriLanka
  (development version, source commit `7e0e41dfb392be984e0837eed3165a6bb3c6d7e0`, data to 2026-06-12).
- **Original data:** Central Bank of Sri Lanka (CBSL) Daily Price Reports.
- **Licence:** GPL-3. The unchanged raw file is kept in `data/raw/` under that licence, with credit.
  I have **not** published this data on any other platform; please use the authors' repository above
  as the canonical source.
- **Integrity:** SHA-256 `848eac65102e7817ec63c54ce98d49f2fa41308f4ade10aecb10fb2841adff3c`
  (checked on every load by `src/data/load.py`). Details: `data/raw/SOURCE.md`.

## What is in this repository
| File | What | Rows |
|---|---|---|
| `data/raw/vegetables.srilanka.rda` | the authors' file, unchanged | 129,232 |
| `data/interim/prices_long.parquet` | same data as a tidy table (my conversion) | 129,232 |
| `data/interim/prices_clean.parquet` | my cleaned Dambulla trading-day table, 6 vegetables | 13,662 |
| `data/processed/features.parquet` | my engineered features and targets for modelling | 13,662 |

**My contribution** is the cleaning, trading-day grid, targets and features (`src/data/`, `src/features/`).
The underlying price observations are the original authors' / CBSL's.

## Raw data: columns
| Column | Type | Description |
|---|---|---|
| `Date` | date | report date, 2016-08-01 to 2026-06-12 |
| `Item` | text | vegetable (15 items, e.g. Beans, Carrot, Tomato, Snake gourd) |
| `Type` | text | `Wholesale` or `Retail` |
| `Market` | text | `Dambulla` or `Pettah` |
| `Price` | number | price in Rs. per kg; may be missing |

## Cleaned table (`prices_clean.parquet`)
| Column | Description |
|---|---|
| `date`, `item` | trading day and vegetable (Beans, Brinjal, Cabbage, Carrot, Pumpkin, Tomato) |
| `price_dmb_wh` / `price_pet_wh` / `price_dmb_rt` | Dambulla wholesale, Pettah wholesale, Dambulla retail (Rs./kg) |
| `price_target` | Dambulla wholesale price used for labels |
| `is_imputed` | 1 if forward-filled (at most 2 trading days) |

## Feature table (`features.parquet`, 42 columns)
Targets: `y_spike` (1 if the price 5 trading days ahead exceeds 1.5 × its 20-day median) and `y_ratio`
(log of that ratio). 33 features in five groups: own-price dynamics, market structure (Pettah spread,
retail margin), cross-vegetable, calendar (Sri Lankan holidays, Poya, festivals, monsoon, season) and
item. Every feature is defined in `reports/feature_dictionary.md`. `split` marks train / calib / test / embargo.

## Preparation steps
Filter to Dambulla wholesale for labels; build one row per trading day (no invented days); forward-fill
at most 2 days; replace probable entry errors (> 3× both neighbours) with missing and log them in
`reports/outliers_fixed.csv`; keep real spikes and the 2022 crisis. See `reports/DECISIONS.md`.

## Known limitations
- 14.6% of raw price rows are missing; market closures leave gaps (4 gaps longer than 7 days).
- Prices are nominal (not inflation-adjusted); the model uses ratios to a trailing median instead.
- Only 6 locally grown vegetables are modelled; imported items are excluded.
- Dambulla and Pettah only; no weather data (off by default).
- The test period (Dec 2025 – Jun 2026) follows Cyclone Ditwah and differs from the training data.
- Data comes from published CBSL reports and may contain transcription errors I could not verify.
