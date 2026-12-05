# 05 — Evaluation Protocol

## Rules
- Chronological only. No random splits, no shuffled K-fold.
- Test block (2025-12-01 → 2026-06-12) is used **once**, after all choices are frozen.
- Every number in the report must be produced by `make evaluate` and saved in `reports/metrics.json`.

## Walk-forward cross-validation (on Train only, for tuning + model comparison)
- Expanding window, 5 folds, each validation fold ≈ 6 months, embargo gap = `h` trading days.
- Implement in `src/evaluation/cv.py` (or `TimeSeriesSplit(n_splits=5, gap=h)` on date-sorted unique dates,
  then map dates → rows so that all items of a date fall in the same fold).
- Report mean ± std across folds for every metric and model.

## Metrics

### Classification (spike warning)
| Metric | Why |
|---|---|
| **PR-AUC (average precision)** | headline metric — spikes are rare |
| ROC-AUC | threshold-free ranking quality |
| Precision, Recall, F1, F2 at the frozen threshold | operational usefulness (F2 favours catching spikes) |
| Balanced accuracy, MCC | robust to imbalance |
| Confusion matrix (counts + normalised) | for the report/viva |
| Brier score + reliability (calibration) curve, ECE | are probabilities trustworthy? |
| Log loss | probabilistic quality |
| **Event-level recall + lead time** | group consecutive spike days into events; an event is "caught" if any warning fires in the `h` days before it starts; report % events caught and median warning lead (days) |
| False alarms per month | practical cost for users |

### Regression (price ratio → price)
| Metric | Notes |
|---|---|
| MAE, RMSE on `y_ratio` | model space |
| MAE, RMSE, **MAPE**, sMAPE in Rs./kg | user space (after back-transform) |
| R² | variance explained |
| Directional accuracy | % correct sign of price change vs today |
| MASE vs naive persistence | < 1 means better than naive |

### Uncertainty (conformal)
- Empirical coverage at 80% and 90% (target vs observed), mean interval width (Rs./kg and ratio)
- Coverage per item and per month (spot drift), Winkler/interval score
- Static split-conformal vs adaptive (ACI) on the Test period

## Comparison tables (save as CSV + Markdown in `reports/tables/`)
1. `cv_classification.md` — all models × classification metrics (mean ± std over folds)
2. `cv_regression.md` — all models × regression metrics
3. `test_classification.md`, `test_regression.md` — final Test results
4. `test_by_item.md` — EBM vs best baseline per vegetable
5. `conformal_coverage.md`
6. `ebm_v1_vs_v2.md` — effect of explanation-driven improvements (`docs/06`)

## Statistical comparison
- Paired bootstrap (block bootstrap by week, 1,000 resamples) of PR-AUC and MAE difference EBM − best baseline
  on Test → 95% CI. Optional Diebold–Mariano test for regression errors.

## Stress tests / slices
- **Cyclone Ditwah aftermath** (2025-11-27 → 2026-01-31) vs rest of Test
- **2022 economic crisis** fold in walk-forward CV
- Festival windows vs normal weeks
- Per item

## Figures (`reports/figures/`)
- PR curves and ROC curves (all models, Test)
- Calibration curves (EBM vs RF vs logistic)
- Confusion matrix heatmap (EBM, Test)
- Forecast vs actual price with 80%/90% bands, per item, over Test (with spike events shaded)
- Coverage over time (rolling 30 days) static vs adaptive conformal
- Metric bar chart with error bars from CV folds

## Gate used by CI (`docs/07`)
Pipeline fails if, on walk-forward CV: EBM PR-AUC < naive persistence PR-AUC, or EBM regressor MASE ≥ 1.0,
or 80% conformal coverage on Calibration-holdout check < 0.70.
