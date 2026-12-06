# CLAUDE.md — Sri Lanka Vegetable Price Spike Early Warning (EBM)

This file is the entry point for Claude Code. Read it fully before doing anything, then read
the doc in `docs/` that matches the task you are on. `docs/09_TASKS.md` is the work plan.

## What this project is

A university Machine Learning assignment (2-week deadline, graded by report + viva).
We forecast **vegetable price spikes 1 week ahead** at Sri Lanka's **Dambulla wholesale market**
using an **Explainable Boosting Machine (EBM)** — a model *not* covered in lectures — with
conformal uncertainty intervals, full evaluation against lecture-covered baselines,
explainable-AI (XAI) features, a deployed interface, and an MLOps pipeline on GitHub.

## Hard constraints (never violate)

1. **No neural networks / deep learning** of any kind (no MLP, LSTM, CNN, transformers, Keras, PyTorch, TF).
2. **Core model must NOT be a lecture-covered model.** Covered in lectures (allowed ONLY as baselines):
   linear regression, logistic regression, SVM (hard/soft margin, linear/poly/RBF kernels),
   decision trees, bagging, random forest. Core model = **EBM** (`interpret` package).
3. **Do not fetch new price records.** Use only the existing `vegetablesSriLanka` dataset
   (GitHub development version, ends 2026-06-12). No scraping of CBSL PDFs, no live APIs at runtime.
4. **Weather data is OPTIONAL and gated** behind `config.yaml: features.use_weather` (default `false`)
   until the student confirms with the lecturer. If enabled, it is a *one-time historical download*
   saved to `data/external/weather_daily.csv` and committed; the app never calls an API at runtime.
5. **Chronological evaluation only.** Never use random train/test splits or shuffled K-fold on this
   time-series data. Fit every scaler/imputer/calibrator on past data only.
6. **No target leakage.** Features at decision date `t` may only use information available at or before `t`.
   Targets look forward `h` trading days. Keep an embargo gap of `h` rows between train/calibration/test.
7. **Python only** (3.11). The dataset ships as an R `.rda` file — read it with `pyreadr`, never require R.

## Stack

| Concern | Tool |
|---|---|
| Data | pandas, numpy, pyreadr, holidays (offline, for Sri Lankan holidays/Poya days) |
| Core model | `interpret` → `ExplainableBoostingClassifier`, `ExplainableBoostingRegressor` |
| Uncertainty | `mapie` (conformal prediction); manual split-conformal fallback in `src/models/conformal.py` |
| Baselines | scikit-learn (LogisticRegression, LinearRegression, SVC/SVR, RandomForest*) |
| Post-hoc XAI (for comparison) | `shap` on the Random Forest baseline |
| Tracking | MLflow (local file store `mlruns/`) |
| API | FastAPI + uvicorn |
| UI | Web dashboard (vanilla JS + Plotly.js, served by FastAPI from `src/api/static/`) |
| CI/CD | GitHub Actions |
| Packaging | Docker (+ docker-compose for api + ui) |
| Monitoring | Evidently (data drift report, train vs test) |
| Quality | ruff, pytest |

APIs of `interpret`, `mapie` (v1 changed its API) and `evidently` (0.7+ changed imports) move fast:
**check the installed version and its docs before writing code against them.** Pin versions in
`requirements.txt` once they work.

## Repository layout (target)

```
veg-price-spike/
├── CLAUDE.md
├── README.md
├── config.yaml                 # all tunables (start by copying config.example.yaml)
├── requirements.txt
├── Makefile                    # make data / features / train / evaluate / explain / app / all
├── Dockerfile
├── docker-compose.yml
├── .github/workflows/
│   ├── ci.yml                  # lint + tests on every push/PR
│   └── train.yml               # manual/scheduled: full pipeline + evaluation gate + artifacts
├── data/
│   ├── raw/vegetables.srilanka.rda      # committed source data (GPL-3, cite authors)
│   ├── external/weather_daily.csv       # only if use_weather=true (one-time download)
│   ├── interim/prices_clean.parquet
│   └── processed/features.parquet
├── src/
│   ├── config.py               # loads config.yaml into a typed object
│   ├── data/load.py            # .rda -> tidy DataFrame
│   ├── data/clean.py           # filtering, gap handling, trading-day index
│   ├── data/weather.py         # one-time download script + loader (gated)
│   ├── features/build.py       # targets + features (see docs/03)
│   ├── features/calendar.py    # holidays, Poya, festival windows
│   ├── models/ebm.py           # EBM train/predict/save/load
│   ├── models/baselines.py     # lecture models + naive baselines
│   ├── models/conformal.py     # MAPIE wrapper + manual split-conformal fallback
│   ├── evaluation/cv.py        # walk-forward splits with embargo
│   ├── evaluation/metrics.py   # all metrics (see docs/05)
│   ├── evaluation/report.py    # tables + plots -> reports/
│   ├── explain/ebm_explain.py  # global/local explanations, term importances
│   ├── explain/shap_rf.py      # SHAP on RF baseline
│   ├── monitoring/drift.py     # Evidently report
│   ├── pipeline.py             # orchestrates end-to-end run, logs to MLflow
│   ├── api/main.py             # FastAPI service
│   └── api/static/             # dashboard front end (index.html, app.css, js/pages/*)
├── models/                     # saved artifacts: ebm_clf.pkl, ebm_reg.pkl, conformal.pkl, metadata.json
├── reports/                    # metrics.json, tables (csv/md), figures (png), drift.html, model_card.md
├── notebooks/                  # EDA only; production logic lives in src/
└── tests/
```

Added during implementation (beyond the target layout above):
`src/data/profile.py` (T2 data profile), `src/features/targets.py` (labels, splits, embargo),
`src/models/base.py` (common model interface), `src/models/train.py` (CV + final fits + registry),
`src/tracking.py` (MLflow on SQLite `mlflow.db`), `src/serving.py` (shared API/UI inference),
`src/explain/improve.py` (v1 → v2 loop, `make improve`), `src/evaluation/model_card.py`,
`src/api/dashboard.py` (dashboard data endpoints `/api/*`), `src/api/static/` (front end),
`src/features/labels.py` (plain-language names), `src/seasonal.py` (seasonal outlook for a future year,
`make outlook`; analogue-days method, see its docstring), `src/api/gateway.py` (opens the port at once, loads the app in the background),
`src/smoke_test.py` (post-deploy checks), `render.yaml` + `docs/12_DEPLOY_RENDER.md`, `requirements-serve.txt`.
The original Streamlit UI was
replaced by the dashboard (see `reports/DECISIONS.md`).
Decision thresholds come from walk-forward out-of-fold predictions, not Calibration — see
`reports/DECISIONS.md`.

## Commands (keep these working)

```bash
make setup      # pip install -r requirements.txt
make data       # load + clean -> data/interim
make features   # -> data/processed/features.parquet
make train      # EBM + baselines, logged to MLflow, artifacts -> models/
make evaluate   # metrics + plots -> reports/
make explain    # XAI outputs -> reports/figures, reports/xai/
make drift      # Evidently -> reports/drift.html
make app        # dashboard + API on http://localhost:8000
make api        # uvicorn src.api.main:app --reload
make all        # data -> features -> train -> evaluate -> explain -> drift
make test       # pytest
```

## Coding conventions

- All tunable values live in `config.yaml`; no magic numbers in code.
- Set and log random seeds (`seed: 42`) everywhere.
- Functions small and pure where possible; I/O at the edges (`pipeline.py`, CLI entry points).
- Type hints + docstrings on public functions. `ruff` clean.
- Every leakage-sensitive function (feature building, splitting) gets a unit test.
- Log every training run to MLflow: params, metrics, artifacts, git commit hash, data hash.
- Plots: matplotlib, saved as PNG in `reports/figures/`, readable titles/axis labels with units (Rs./kg).

## Docs index

| Doc | Read when |
|---|---|
| `docs/01_PROJECT_BRIEF.md` | Always first: problem, assignment requirements, scope |
| `docs/02_DATA.md` | Loading, cleaning, splits, optional weather |
| `docs/03_FEATURES_AND_TARGETS.md` | Building labels and features |
| `docs/04_MODELING.md` | EBM, baselines, conformal, tuning |
| `docs/05_EVALUATION.md` | Metrics, CV protocol, test protocol, stress tests |
| `docs/06_EXPLAINABILITY.md` | XAI outputs + the explanation-driven improvement loop |
| `docs/07_MLOPS_DEPLOYMENT.md` | MLflow, CI/CD, Docker, deployment, drift |
| `docs/08_UI_SPEC.md` | Dashboard pages + FastAPI endpoints |
| `docs/09_TASKS.md` | The ordered task list with acceptance criteria |
| `docs/10_VIVA_NOTES.md` | Theory to explain in the viva (EBM vs RF etc.) |

## When unsure

Prefer the simpler option that keeps the pipeline reproducible and leak-free, note the decision in
`reports/DECISIONS.md` (date, decision, reason), and move on. Ask the student only for things that
change scope (e.g. enabling weather, adding vegetables, changing the spike definition).
