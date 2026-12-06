# 11 — Viva demo script (< 10 minutes)

Rehearse with a stopwatch. Every step uses committed artifacts; nothing needs editing.

## 0. Before the viva (once)
```bash
make setup            # .venv with requirements
make all              # optional: regenerate everything (~30 min); artifacts are already committed
docker compose build  # pre-build the image so the demo starts instantly
```
Open tabs: GitHub repo → Actions; `make mlflow` (http://localhost:5000); the deployed Render URL (and the **Verify deploy** run in GitHub Actions).

## 1. Problem + data (1 min)
- README top section: 1-week-ahead spike warning at Dambulla; CBSL data via `vegetablesSriLanka`.
- `reports/data_profile.md`: trading days Mon–Fri, coverage table → 6 vegetables chosen by rule.
- `reports/figures/profile/price_Beans.png`: 2022 crisis doubles prices → why ratio-to-median targets.

## 2. Reproducible pipeline + CI (1.5 min)
- `Makefile` → `make help`; `src/pipeline.py` steps.
- GitHub → Actions → **CI** (lint + 80 tests incl. leakage tests) → **Train** workflow run: pipeline,
  then the **evaluation gate** step, then uploaded artifacts.
- `tests/test_features.py::test_features_never_see_the_future` — explain the future-scramble test.

## 3. Experiment tracking (1 min)
- MLflow UI: experiment `veg-spike-cv` (every baseline + EBM grid point, per-fold metrics),
  `veg-spike-final` (final run tagged with git commit + data SHA-256).
- Models tab: `veg_spike_ebm_clf` / `veg_spike_ebm_reg` with alias **production**.

## 4. Results (2 min)
- `reports/tables/cv_classification.md` → EBM vs baselines (mean ± std over 5 folds).
- `reports/tables/test_classification.md`, `test_regression.md`, `conformal_coverage.md`.
- `reports/figures/test_pr_roc.png`, `test_coverage_over_time.png` (static vs adaptive conformal).
- `reports/tables/test_slices.md`: Cyclone Ditwah aftermath vs rest.

## 5. Explainability + v1 → v2 (2 min)
- `reports/figures/xai_global_importance_clf.png`, a shape function, `xai_seasonal_profile.png`.
- `reports/xai/improvement_log.md` + `reports/tables/ebm_v1_vs_v2.md`: observation → change → CV.
- `reports/figures/xai_ebm_vs_shap.png`: exact EBM vs approximate SHAP.

## 6. Live app (2 min)
```bash
docker compose up     # dashboard http://localhost:8000 · API docs http://localhost:8000/docs
```
- Dashboard: Overview (set the date to 2025-12-08, a week after Cyclone Ditwah: the whole market board turns red,
  and the × marks show what prices really did) → click a vegetable → Explain & what-if (waterfall adds up exactly;
  move "Price today vs 4-week median" and watch the risk change) → Next year (seasonal outlook: what it is, and why it is not a daily forecast) → Track record → What the model learned →
  Performance (EBM is highlighted, not hidden) → Monitoring.
- API `/docs`: try `POST /predict` and `POST /explain`.

## 7. Monitoring (0.5 min)
- `reports/drift.html` (Evidently), `reports/tables/retraining_policy.md`: months the policy
  would have triggered retraining, and why. Say clearly: no new data → simulated, not live.
