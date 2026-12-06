# 07 — MLOps and Deployment

Goal for the viva: show a **reproducible, automated, monitored** pipeline — not just a notebook.

## 1. Reproducibility
- `config.yaml` holds every tunable; its snapshot is saved into `models/metadata.json` and logged to MLflow.
- `make all` runs the full pipeline from `data/raw` to `reports/`.
- Seeds fixed; library versions pinned in `requirements.txt` (pin after first green run).
- Data provenance: SHA-256 of `data/raw/vegetables.srilanka.rda` checked at load; mismatch → hard error.
- Optional: DVC for `data/processed` and `models/` — skip unless time allows (files are small; Git + artifacts suffice).

## 2. Experiment tracking — MLflow
- Local file store `mlruns/` (gitignored). Experiment names: `veg-spike-cv`, `veg-spike-final`.
- Log per run: params (model, hyperparams, features groups, threshold, horizon), metrics (all of `docs/05`),
  artifacts (figures, tables, model pickles), tags (git commit, data hash, `use_weather`).
- Register the final EBMs in the MLflow model registry (`veg_spike_ebm_clf`, `veg_spike_ebm_reg`) with alias
  `production` (MLflow ≥ 2.9 replaced stages with aliases) for the chosen version — show this in the viva (`mlflow ui`).

## 3. Pipeline orchestration — `src/pipeline.py`
Steps (each also a Make target): `load → clean → features → split → tune(CV) → fit final → conformalize →
evaluate → explain → drift → write metadata`. Each step reads/writes files in `data/`, `models/`, `reports/`
so steps can be rerun independently. CLI: `python -m src.pipeline --steps all`.

## 4. CI/CD — GitHub Actions
### `.github/workflows/ci.yml` (on push + PR)
- Setup Python 3.11, cache pip, `pip install -r requirements.txt`
- `ruff check .`
- `pytest -q` (unit tests incl. leakage tests; a tiny synthetic fixture so CI is fast)
- Smoke test: build features on a 2-item, 1-year subset and train a small EBM (`max_rounds=200`).

### `.github/workflows/train.yml` (manual `workflow_dispatch` + optional weekly schedule)
- Runs `make all` on the committed data.
- **Evaluation gate** (`docs/05`): fail the job if EBM does not beat naive persistence / MASE ≥ 1 /
  coverage check fails.
- Uploads `models/` and `reports/` as workflow artifacts; on `main`, commits updated `reports/metrics.json`
  and `models/` (or attaches them to a GitHub Release `model-vX.Y`).
- Note: with no new data, scheduled retraining is a demonstration of the mechanism; say so honestly in the viva.

### `.github/workflows/docker.yml` (optional)
- Build the image on tag push; push to GitHub Container Registry (GHCR).

## 5. Serving
### FastAPI (`src/api/main.py`)
- Loads `models/*.pkl` + `metadata.json` once at startup.
- Endpoints: see `docs/08`. Pydantic request/response models, input validation (known item, date within data).
- `GET /health` returns model version, data hash, training dates.

### Web dashboard (`src/api/static/`, served by FastAPI; originally specified as Streamlit)
- Reads precomputed predictions (`reports/predictions_test.parquet`) and explanation CSVs for speed;
  can also call the EBM directly for what-if.
- Deploy target: any container host. The single Docker image runs the dashboard and API on port 8000
  (e.g. **Hugging Face Spaces** with the Docker SDK, Render, Fly.io). Model + data files are in the repo (small).

### Docker
- `Dockerfile`: python:3.11-slim, install requirements, copy `src/ models/ reports/ config.yaml`.
- `docker-compose.yml`: one `app` service; dashboard and API are served together on port 8000 (the Streamlit UI on 8501 was replaced).
- Viva demo: `docker compose up` → open http://localhost:8000 → pick vegetable → show forecast + explanation.

## 6. Monitoring — Evidently (`src/monitoring/drift.py`)
- Data drift report: reference = Train features, current = Test features → `reports/drift.html`.
- Also a target/prediction drift view and a summary JSON (`reports/drift_summary.json`) with drifted-feature share.
- Interpret in the report: expect drift after Cyclone Ditwah; tie it to conformal coverage changes and to
  the ACI (adaptive conformal) results.
- Check the installed Evidently version — imports changed in 0.7+ (e.g. `from evidently import Report`,
  `from evidently.presets import DataDriftPreset`) vs older (`from evidently.report import Report`,
  `from evidently.metric_preset import DataDriftPreset`).

## 7. Retraining policy (documented, demonstrated)
Retrain trigger (written in README): drifted-feature share > 30% OR rolling 60-day conformal coverage
< target − 10 pts OR rolling PR-AUC below naive. With no new data in this project, the policy is
demonstrated on the historical Test period (simulate monthly batches and show when it would have fired).

## 8. Repo hygiene
`.gitignore`: `mlruns/`, `__pycache__/`, `.venv/`, `data/interim/`, `data/processed/` (regenerated).
README: badges (CI status), quickstart, architecture diagram (Mermaid), screenshots, data credit, licence note
(GPL-3 data → state it clearly).
