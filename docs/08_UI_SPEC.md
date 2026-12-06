# 08 — Interface Specification

> **Implementation note (2026-12-06):** the pages below were first built in Streamlit and then replaced by
> a web dashboard served by FastAPI (`src/api/static/`, data from `src/api/dashboard.py`). Pages map as:
> Forecast → **Overview** (market board + focused vegetable), Why? + What-if → **Explain & what-if**,
> Model insights → **What the model learned**, Performance → **Performance** and **Track record**,
> drift/policy → **Monitoring**, About → **About**. The Streamlit text is kept as the original spec.

## Dashboard (originally specified as a Streamlit app)
Sidebar (global): vegetable selector, date selector (limited to Test period by default; toggle to allow
any date in data), model version shown (from `metadata.json`), link to GitHub repo.

### Page 1 — Forecast
- Headline cards: today's price (Rs./kg), forecast price in ~1 week, 80% interval, **spike risk %** with a
  coloured badge (Low < 20%, Medium 20–50%, High > 50% — thresholds from config, and show the frozen
  decision threshold).
- Chart: last 60 trading days of actual price + trailing median line + spike threshold line
  (`threshold × median`) + forecast point with 80% and 90% bands; actual future value overlaid when known
  (Test period), spike events shaded.
- Plain-language summary generated from top explanation terms, e.g.
  "High risk: price already 18% above its 4-week median, volatility rising, and New Year festival in 6 days."

### Page 2 — Why? (local explanation)
- Waterfall/bar chart of term contributions for the selected (item, date), sorted by absolute value,
  intercept shown, final log-odds → probability.
- Table: feature, value, contribution.
- Toggle: classifier (spike risk) vs regressor (price ratio) explanation.

### Page 3 — What-if
- Sliders for 3–5 editable inputs (e.g. `r_lag_0`, `vol_20`, `days_to_next_holiday`, rain features if enabled).
- Shows new probability and the per-term change (additivity makes this exact).

### Page 4 — Model insights (global)
- Global importance bar chart.
- Shape-function plots for top features (selectable), with error bands.
- Interaction heatmaps.
- Seasonal spike profile per vegetable.

### Page 5 — Performance
- Test metrics table: EBM vs all baselines (from `reports/tables/`).
- PR curve, calibration curve, confusion matrix, coverage over time.
- EBM v1 vs v2 table (explanation-driven improvement).
- Drift summary + link/embed of `reports/drift.html`.

### Page 6 — About
Problem, data source + licence credit, method summary (EBM + conformal), limitations, model card link.

UX rules: Rs./kg everywhere, dates in YYYY-MM-DD, colour-blind-safe palette, every chart titled, no raw
log-odds without a probability next to it, cache data loading with `st.cache_data` / models with `st.cache_resource`.

## FastAPI (`src/api/main.py`)
| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/health` | — | `{status, model_version, data_sha256, train_period, test_period}` |
| GET | `/items` | — | list of supported vegetables |
| POST | `/predict` | `{item, date}` | `{price_today, median_ref, spike_probability, spike_flag, threshold, price_forecast, interval_80:[lo,hi], interval_90:[lo,hi]}` |
| POST | `/explain` | `{item, date, target: "spike"|"price"}` | `{intercept, contributions:[{term, value, contribution}], prediction}` |
| POST | `/whatif` | `{item, date, overrides:{feature: value}}` | `{base_prediction, new_prediction, delta_by_term}` |
| GET | `/metrics` | — | contents of `reports/metrics.json` |

Validation: unknown item → 422; date without enough history (needs `W` prior trading days) → 422 with message.
Include auto-generated OpenAPI docs (`/docs`) in the viva demo.
