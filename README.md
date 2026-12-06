# Vegetable Price Spike Early Warning — Dambulla, Sri Lanka

[![CI](https://github.com/vihangasath/vegetableML/actions/workflows/ci.yml/badge.svg)](https://github.com/vihangasath/vegetableML/actions/workflows/ci.yml)
[![Train](https://github.com/vihangasath/vegetableML/actions/workflows/train.yml/badge.svg)](https://github.com/vihangasath/vegetableML/actions/workflows/train.yml)

**Live app:** https://spike-watch.onrender.com (API docs at `/docs`; the free instance can take ~3 min to wake)
**Code:** https://github.com/vihangasath/vegetableML

A **1-week-ahead, explainable warning** that a vegetable's wholesale price at Dambulla is about
to spike, with a price forecast and an honest uncertainty interval.

- **Core model:** Explainable Boosting Machine (EBM, a boosted GA²M) — glass-box, every
  prediction is an exact sum of per-feature contributions.
- **Uncertainty:** split-conformal prediction intervals (80% / 90%), plus adaptive conformal
  inference (ACI) for the drifting post-cyclone period.
- **Evaluation:** walk-forward CV with embargo, a single untouched Test block, naive + lecture
  baselines (logistic, linear/ridge, SVM, random forest), block-bootstrap CIs, stress slices.
- **Dashboard:** a web app (Overview market board, a seasonal **Next year** outlook, Explain & what-if,
  Track record, Model insights, Performance, Monitoring) served by the same FastAPI process; light/dark, mobile-friendly, offline.
- **MLOps:** `make all` reproduces everything; MLflow tracking + model registry; GitHub Actions
  CI (lint + leakage tests) and a training workflow with an evaluation gate; Docker (API + UI);
  Evidently drift report and a simulated retraining policy.

## Results (Test block 2025-12-01 → 2026-06-12, evaluated once)

Spike = price in 5 trading days > 1.5 × its 20-trading-day median. 6 vegetables (Beans, Brinjal,
Cabbage, Carrot, Pumpkin, Tomato); 22.5% of Test rows are spikes.

| Spike warning | PR-AUC | ROC-AUC | F1 | Event recall | Brier |
|---|---|---|---|---|---|
| **EBM v2** | **0.672** | 0.885 | 0.639 | **0.643** | 0.116 |
| SVM (RBF) | 0.695 | 0.896 | 0.657 | 0.607 | 0.107 |
| Random forest *(best baseline in CV)* | 0.687 | 0.890 | 0.662 | 0.571 | 0.117 |
| Logistic regression | 0.682 | 0.890 | 0.663 | 0.536 | 0.154 |
| Naive persistence | 0.640 | 0.848 | 0.559 | 0.357 | – |

| Price forecast | MAE (Rs./kg) | MASE | R² | 80% interval coverage |
|---|---|---|---|---|
| **EBM v2** + conformal | 58.3 | 0.922 | 0.564 | 0.775 static · 0.801 adaptive |
| Ridge regression | 58.5 | 0.909 | 0.556 | – |
| Naive persistence | 64.5 | 1.000 | 0.471 | – |

- EBM beats naive persistence and is **within 0.015 PR-AUC of the best CV baseline** (random
  forest; block-bootstrap 95% CI of the difference [−0.056, +0.026]) while being fully
  interpretable — and it catches the **most spike episodes** (64%, median 8 trading days ahead).
- Walk-forward CV (Train, 5 folds): EBM PR-AUC 0.616 vs naive 0.602, RF 0.621; best-calibrated
  probabilities (Brier 0.093). Evaluation gate: **passed**.
- Explanation-driven v1 → v2: removed a jagged `week_of_year` term and made spike risk monotone in
  today's price ratio → regressor MAE 0.2430 → 0.2420 at equal PR-AUC
  (`reports/xai/improvement_log.md`).
- Learned seasonality: spike risk peaks in January and April–May (New Year season, Vesak, SW
  monsoon onset); Tomato is the most spike-prone item (`reports/figures/xai_seasonal_profile.png`).

Full tables: `reports/tables/`, metrics: `reports/metrics.json`, model card: `reports/model_card.md`.

## Architecture

```mermaid
flowchart LR
    A[data/raw/vegetables.srilanka.rda<br/>SHA-256 checked] --> B[load + profile]
    B --> C[clean<br/>trading-day grid, outliers, ≤2-day ffill]
    C --> D[targets + features<br/>y_spike, y_ratio, 33 features A–E]
    D --> E[walk-forward CV<br/>baselines + EBM grid]
    E --> F[final fit on Train<br/>threshold from out-of-fold preds, conformal on Calibration]
    F --> G[Test evaluation once<br/>metrics.json, tables, figures]
    F --> H[XAI<br/>shapes, interactions, SHAP vs EBM]
    G --> I[drift + retraining policy<br/>Evidently]
    G --> J{evaluation gate}
    F --> K[(models/ + MLflow registry)]
    K --> L[FastAPI :8000]
    K --> M[Web dashboard :8000<br/>same FastAPI process]
```

## Quickstart

```bash
make venv && make setup   # Python 3.11 virtualenv + dependencies
make all                  # data -> features -> train -> evaluate -> explain -> drift -> gate (~30 min)
make app                  # dashboard on http://localhost:8000 (API docs at /docs)
make test                 # unit tests (incl. leakage tests)
make mlflow               # MLflow UI on http://localhost:5000
docker compose up --build # dashboard + API in one container
make help                 # every command
```

A step-by-step training walk-through is in `notebooks/01_training.ipynb` (kernel: the project `.venv`; ~5 min); a full written report is `docs/Project_Report.pdf`.

Trained artifacts (`models/`) and reports (`reports/`) are committed, so `make app`, `make api`
and `docker compose up` work straight after cloning, without retraining.

## Deploy (Render, free plan)

`render.yaml` is a Blueprint: Render → *New* → *Blueprint* → pick this repo. Deploys are gated on CI,
verified by `.github/workflows/deploy-verify.yml`, and kept warm by `uptime.yml`. Full guide:
[`docs/12_DEPLOY_RENDER.md`](docs/12_DEPLOY_RENDER.md).

## Repository map

| Path | What |
|---|---|
| `config.yaml` | every tunable (single source of truth, validated by `src/config.py`) |
| `src/data/` | load (`.rda` via pyreadr, SHA-256 check), profile, clean |
| `src/features/` | targets + splits/embargo, calendar (holidays, Poya, festivals), features |
| `src/models/` | baselines, EBM, conformal, training orchestration |
| `src/evaluation/` | metrics, walk-forward CV, Test report + gate, model card |
| `src/explain/` | EBM explanations, SHAP on RF, explanation-driven v1 → v2 loop |
| `src/monitoring/drift.py` | Evidently drift + retraining-policy simulation |
| `src/api/`, `src/serving.py` | FastAPI service, web dashboard (`src/api/static/`), shared inference layer |
| `reports/` | data profile, decisions log, tables, figures, metrics.json, model card |
| `docs/` | project brief, design docs, task plan, viva notes, demo script |

## Data and licence

**Dataset link / data card:** [`DATA_CARD.md`](DATA_CARD.md) — source, credit, record counts, columns and limitations. The data is not mine: the canonical source is [thiyangt/vegetablesSriLanka](https://github.com/thiyangt/vegetablesSriLanka), and I have not republished it elsewhere.

Prices come from the `vegetablesSriLanka` dataset by Thiyanga S. Talagala, Thisuri Jayarathne and
Priyanga Dilini Talagala (University of Sri Jayewardenepura), compiled from **Central Bank of Sri
Lanka Daily Price Reports**, distributed under **GPL-3**
([thiyangt/vegetablesSriLanka](https://github.com/thiyangt/vegetablesSriLanka)). The raw file is
redistributed unchanged in `data/raw/` under that licence; provenance and hash in
`data/raw/SOURCE.md`. No new price records are fetched; the app makes no external calls.

## Limitations

Advisory only. No weather features (gated pending approval). Prices are nominal; market closures
leave gaps. The Test period follows Cyclone Ditwah (Nov 2025) and differs strongly from the
training data — see `reports/drift.html` and `reports/model_card.md`. Retraining is demonstrated
on historical data, not live.
