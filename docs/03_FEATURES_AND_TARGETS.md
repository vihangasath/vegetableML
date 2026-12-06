# 03 — Targets and Features

Notation: `p_t` = Dambulla wholesale price of an item on trading day `t`.
`h` = forecast horizon in trading days (`config: horizon: 5` ≈ 1 week, since markets trade ~5–6 days/week —
confirm from the data profile and set `h` so it spans ~7 calendar days).
`W` = trailing window (`config: baseline_window: 20` trading days ≈ 4 weeks).

## Reference level
`m_t = median(p_{t-W+1} … p_t)` — trailing median **including** today, computed with `min_periods = 15`.

## Targets (computed per item, strictly forward-looking)
| Name | Formula | Type |
|---|---|---|
| `y_ratio` | `log(p_{t+h} / m_t)` | regression target |
| `y_spike` | `1 if p_{t+h} / m_t > spike_threshold else 0` | classification target |

- `spike_threshold` was planned as 1.30 but the T3 rule selected **1.50** (Train spike rate 17.2 %; 1.30 gave 25.8 %); see `reports/DECISIONS.md`. In T3, report the positive rate per item for 1.20 / 1.30 / 1.50
  and choose a threshold giving roughly 8–20% positives overall; log the choice in `DECISIONS.md`.
- Rows where `p_{t+h}` or `m_t` is NA are dropped from training/evaluation (not imputed).
- Why ratio/log targets: prices roughly tripled through the 2022 economic crisis; ratios to a recent
  baseline make a "spike" mean the same thing in 2017 and 2026 and stabilise variance.
- Display conversion: `price_forecast = m_t * exp(y_ratio_pred)`; intervals converted the same way.

## Features (all use data at or before `t` only)

### A. Own-price dynamics (per item)
- `r_lag_k = log(p_{t-k} / m_t)` for k ∈ {0, 1, 2, 5, 10, 20}
- `ret_k = log(p_t / p_{t-k})` for k ∈ {1, 5, 10, 20}  (momentum)
- `vol_10`, `vol_20` = std of daily log returns over the window
- `z_20 = (p_t − mean_20) / std_20`
- `max_ratio_20 = max(p_{t-19..t}) / m_t`, `min_ratio_20`
- `days_since_last_spike` (in trading days; uses past spikes only, i.e. labels that resolved ≤ t)
- `is_imputed_recent` = count of imputed days in last 5

### B. Market structure
- `spread_pettah = log(pettah_wh_t / p_t)` (Colombo vs Dambulla)
- `retail_margin = log(dambulla_rt_t / p_t)`
- Their 5-day changes.

### C. Cross-vegetable signals (from the other selected items, same day)
- `basket_ratio = median over other items of log(p_other_t / m_other_t)` — market-wide supply shock signal
- `upcountry_basket_ratio` — same, restricted to up-country items (Beans, Carrot, Cabbage, Leeks…)

### D. Calendar (offline; `holidays` package `holidays.LK()` — verify it includes Poya days; else hard-code a Poya list in `src/features/calendar.py`)
- `dow`, `month`, `week_of_year`
- `days_to_next_holiday`, `days_since_last_holiday`
- `is_festival_window`: Sinhala & Tamil New Year (Apr 1–20), Vesak week, Christmas–New Year (Dec 15–Jan 5), Deepavali week
- `season`: Maha (Oct–Mar) / Yala (Apr–Sep) / inter-monsoon flags
- `post_ditwah` flag (2025-11-27 → 2026-01-31) — for stress-test slicing; include as a feature only if justified in DECISIONS.md

### E. Item identity
- `item` (categorical) — lets the pooled EBM learn item-specific offsets; candidate interaction terms `item × month`, `item × r_lag_0`.

### F. Weather (ONLY if `use_weather: true`)
Mapped per item to its growing areas (`docs/02` table), mean over that item's areas:
- `rain_sum_7`, `rain_sum_14`, `rain_sum_30` ending at `t` and **lagged** versions ending at `t−7`, `t−14`
- `rain_anom_30` = 30-day rain minus same-calendar-window climatology (climatology computed on Train years only)
- `tmax_mean_14`
- `dry_spell_days` (consecutive days < 1 mm)

## Leakage tests (must exist in `tests/test_features.py`)
1. Shuffling/altering any price after `t` must not change features at `t`.
2. `y_*` at `t` must change if `p_{t+h}` changes.
3. Climatology/scalers/imputers are fit on Train dates only.
4. `days_since_last_spike` uses only spikes whose label date `t+h ≤ t_current`.

## Output
`data/processed/features.parquet` with columns: `date, item, y_ratio, y_spike, m_t, p_t, <features…>, split`
(`split ∈ {train, calib, test, embargo}`).
Write `reports/feature_dictionary.md` listing every feature, formula, and group (A–F).
