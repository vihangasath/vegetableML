# 09 — Task Plan (2 weeks)

Work top to bottom. Each task lists acceptance criteria; do not start the next task until they pass.
Update the checkbox and add a one-line note when done. Log decisions in `reports/DECISIONS.md`.

## Week 1 — Data, features, models, evaluation

### T1 · Scaffold (Day 1)
- [x] Create the repo layout from `CLAUDE.md`, `config.yaml`, `Makefile`, `requirements.txt`, `.gitignore`, empty modules, `tests/`. — done 2026-12-06; stubs name the task that fills them.
- [x] `src/config.py` loads `config.yaml` (dataclass/pydantic), single source of truth. — pydantic, frozen, validates split order + embargo ≥ horizon; 14 tests.
- [x] CI workflow `ci.yml` with ruff + pytest (passing on an empty test). — green locally and on GitHub Actions (run 47558352321).
- **Accept:** `make setup && make test` green locally and on GitHub Actions.

### T2 · Load + profile data (Day 1–2)
- [x] `src/data/load.py` reads `data/raw/vegetables.srilanka.rda` via pyreadr, checks SHA-256 from `data/raw/SOURCE.md`. — hard error on mismatch; tested.
- [x] `reports/data_profile.md` + per-item plots (see `docs/02`). — `src/data/profile.py`, 15 plots in `reports/figures/profile/`.
- [x] Select 4–6 local vegetables (≥ 85% coverage 2019–2026); record in DECISIONS.md. — Brinjal, Tomato, Cabbage, Beans, Pumpkin, Carrot.
- **Accept:** profile shows date range ends 2026-06-12, item list, missingness table; selection justified.

### T3 · Clean + targets (Day 2)
- [x] `src/data/clean.py`: trading-day index, ≤ 2-day ffill with `is_imputed`, outlier fix log. — 13,662 rows, 3 outliers fixed, 195 imputed days.
- [x] Targets `y_ratio`, `y_spike` (`docs/03`); positive-rate table for thresholds 1.2/1.3/1.5 per item; choose threshold. — `src/features/targets.py`; threshold 1.50 (17.2% train).
- [x] Split assignment with embargo (`docs/02`). — 60 embargo rows; 12 new tests (35 total).
- **Accept:** tests for target correctness + embargo pass; spike rate 8–20% overall at chosen threshold (or justified).

### T4 · Features (Day 3)
- [x] Groups A–E (+F only if `use_weather: true`) in `src/features/`. — 33 features, `build.py` + `calendar.py`.
- [x] `reports/feature_dictionary.md`. — generated from the feature registry.
- [x] Leakage tests (`docs/03`). — future-scramble, label, spike-recency, basket tests; 43 total.
- **Accept:** `make features` writes `features.parquet`; all leakage tests pass.

### T5 · Baselines + CV framework (Day 4)
- [ ] `src/evaluation/cv.py` walk-forward with embargo, date-grouped folds.
- [ ] `src/evaluation/metrics.py` implementing every metric in `docs/05`.
- [ ] Naive, seasonal naive, logistic, linear/ridge, SVM, RF baselines with MLflow logging.
- **Accept:** `reports/tables/cv_classification.md` and `cv_regression.md` exist for baselines.

### T6 · EBM v1 (Day 5–6)
- [ ] `src/models/ebm.py`: classifier + regressor, small tuning grid on CV, MLflow logging.
- [ ] Threshold selection on Calibration.
- **Accept:** EBM rows added to CV tables; EBM PR-AUC > naive persistence.

### T7 · Conformal intervals (Day 6)
- [ ] `src/models/conformal.py`: manual split-conformal + MAPIE version (if API works) + ACI on Test.
- **Accept:** Calibration-holdout coverage within ±7 pts of target at 80% and 90%.

### T8 · XAI + improvement loop → EBM v2 (Day 7–8)
- [ ] Global/local/interaction explanations, SHAP on RF (`docs/06` A–C).
- [ ] Run the improvement checklist (`docs/06` D); log in `reports/xai/improvement_log.md`.
- [ ] `reports/tables/ebm_v1_vs_v2.md`.
- **Accept:** ≥ 3 documented observations → changes with before/after CV metrics; v2 frozen.

## Week 2 — Final evaluation, deployment, MLOps, report

### T9 · Final test evaluation (Day 9)
- [ ] Fit final models (Train), conformalize (Calibration), evaluate once on Test.
- [ ] All Test tables + figures from `docs/05`, bootstrap CIs, Ditwah slice, per-item table.
- [ ] `reports/predictions_test.parquet` (item, date, actual, preds, intervals, probability, top-3 contributions).
- **Accept:** `make evaluate` regenerates every Test number; `metrics.json` complete.

### T10 · API (Day 10)
- [ ] FastAPI endpoints from `docs/08` with pydantic schemas + tests (`TestClient`).
- **Accept:** `make api`, `/docs` works, tests green.

### T11 · Streamlit UI (Day 10–11)
- [ ] Six pages from `docs/08`.
- **Accept:** runs locally with `make app`; every page renders for every selected vegetable in Test.

### T12 · MLOps wiring (Day 11–12)
- [ ] `src/pipeline.py` + `make all`; MLflow registry for final models.
- [ ] `train.yml` workflow with evaluation gate + artifacts; Dockerfile + compose.
- [ ] Evidently drift report + retraining-policy simulation (`docs/07` §6–7).
- [ ] Deploy Streamlit (Community Cloud or HF Spaces); add URL to README.
- **Accept:** green `train.yml` run on GitHub; `docker compose up` serves API + UI; public app URL works.

### T13 · Documentation (Day 13)
- [ ] README (quickstart, architecture Mermaid diagram, screenshots, results summary, data credit/licence).
- [ ] `reports/model_card.md`.
- [ ] Report draft sections: problem, data, method (EBM + conformal theory), experiments, results, XAI, MLOps, limitations.
- **Accept:** a fresh clone + `make setup && make all && make app` works following README only.

### T14 · Viva prep (Day 14)
- [ ] Demo script: GitHub Actions run → MLflow UI → docker compose → UI walk-through (forecast, why, what-if) → drift report.
- [ ] Rehearse `docs/10_VIVA_NOTES.md` Q&A.
- **Accept:** demo runs end-to-end in < 10 minutes without editing code.

## If behind schedule — cut in this order
1. Classifier conformal prediction sets
2. FIGS second model
3. Docker workflow to GHCR
4. What-if page (keep the explanation page)
5. ACI adaptive conformal (keep static split-conformal)
Never cut: chronological evaluation, baselines, EBM explanations, v1→v2 loop, deployed UI, CI.
