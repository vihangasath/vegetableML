# Decisions log

One entry per non-obvious choice: date, decision, reason. Cited in the report and viva.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-06 | Config is validated with pydantic (typed, frozen, unknown keys rejected) | Typos and leaky settings (overlapping splits, embargo < horizon) fail at load time instead of silently corrupting results |
| 2026-12-06 | `requirements.txt` uses lower bounds until the first full green run, then exact pins | Lets us pick up current `interpret`/`mapie`/`evidently` APIs while building, then freeze for reproducibility |
| 2026-12-06 | Cap `pandas<3` | `evidently 0.7.23` fails to import on pandas 3.x (it imports a removed pandas internal). Found on first install; using pandas 2.3.3 |
| 2026-12-06 | Vegetables: **Brinjal, Tomato, Cabbage, Beans, Pumpkin, Carrot** (Dambulla wholesale coverage 97.4–97.9% since 2019) | Rule from docs/02: local only, ≥85% coverage, ≤6 items, highest coverage first. Gives 3 up-country (Beans, Carrot, Cabbage) + 3 low-country (Tomato, Brinjal, Pumpkin) items for the cross-vegetable basket features |
| 2026-12-06 | Snake gourd not selected (96.7%, rank 7) | Qualifies, but the 6-item cap applies; margin to Carrot is 0.7 pts. Can be swapped in later without code changes (config only) |
| 2026-12-06 | Green Chilli excluded | Series only starts 2021-01-01 → 71.8% coverage; too little pre-2021 training history |
| 2026-12-06 | Horizon `h = 5` trading days confirmed | Reports are Mon–Fri (Saturday twice, Sunday never); median 5 trading days per ISO week every year → 5 trading days ≈ 7 calendar days |
| 2026-12-06 | Trading day = date with ≥1 non-missing Dambulla price (2,277 days) | 27 of the 2,304 dates in the file have no Dambulla price at all and are not market days for our purpose |
| 2026-12-06 | Known long gaps kept, not filled: 2017-04-18→05-31 (43 days), 2020-04-03→04-20 (17 days, COVID lockdown) | ffill is capped at 2 trading days (docs/02), so these stay missing; rolling windows with min_periods handle them in T3/T4 |
| 2026-12-06 | **Spike threshold = 1.50** (was default 1.30) | Train-only positive-rate table (`reports/tables/spike_rates.md`): 1.20 → 31.8%, 1.30 → 25.8%, 1.50 → 17.2%. Only 1.50 lands in the 8–20% range from docs/03; per item 12.5% (Carrot) – 23.8% (Tomato). Chosen on Train only, never Calib/Test |
| 2026-12-06 | Spike rate differs strongly by block at 1.50: Train 17.2%, Calib 6.8%, Test 22.5% | Real distribution shift (calm mid-2025 vs Cyclone Ditwah aftermath). Consequences: few Calib positives (~46) for threshold tuning; expect calibration drift on Test; motivates adaptive conformal + drift report |
| 2026-12-06 | Labels use the **un-imputed** future price (`price_target`); features use the 2-day-filled price | A forward-filled future price is a copy of an older price, i.e. an invented label. Rows whose future price is missing get NaN labels and are dropped |
| 2026-12-06 | Forward-fill only gaps whose total length ≤ 2 trading days (not `ffill(limit=2)`) | `limit=2` would fill the first 2 days of long closures (e.g. 43-day 2017 gap), inventing prices; docs/02 says longer gaps stay NA |
| 2026-12-06 | Outlier fix uses the next day's price (mild look-ahead) | Only 3 values fixed (1 in the target series: Carrot 2024-07-11, 365→68→210). Standard data-entry cleaning; documented as a limitation rather than skipped |
| 2026-12-06 | Embargo defined by label date: row t in a block is embargoed if t+h trading days falls after the block end | Equals the last h=5 trading days per boundary (60 rows); tested in `tests/test_targets.py` |
| 2026-12-06 | Targets/splits live in `src/features/targets.py` (not `build.py`) | Keeps leakage-critical label code small and separately tested; `build.py` (T4) imports it |
