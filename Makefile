# Every command the project needs, in one place. Run `make help` to list them.
# Uses .venv/bin/python if a virtualenv exists, otherwise whatever `python` is on PATH (e.g. in CI).

VENV := .venv
PY   := $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python)

.PHONY: help venv setup data features train evaluate explain drift gate outlook improve all app api test lint format clean docker mlflow

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

venv:  ## create .venv with Python 3.11
	python3.11 -m venv $(VENV)

setup:  ## install dependencies
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

data:  ## load + clean -> data/interim
	$(PY) -m src.pipeline --steps data

features:  ## -> data/processed/features.parquet
	$(PY) -m src.pipeline --steps features

train:  ## EBM + baselines -> models/, logged to MLflow
	$(PY) -m src.pipeline --steps train

evaluate:  ## metrics + plots -> reports/
	$(PY) -m src.pipeline --steps evaluate

explain:  ## XAI outputs -> reports/figures, reports/xai
	$(PY) -m src.pipeline --steps explain

drift:  ## Evidently -> reports/drift.html
	$(PY) -m src.pipeline --steps drift

gate:  ## fail if EBM does not beat naive / MASE >= 1 / coverage too low
	$(PY) -m src.pipeline --steps gate

outlook:  ## seasonal outlook for next year -> reports/seasonal_outlook.json
	$(PY) -m src.seasonal

improve:  ## explanation-driven loop: EBM v1 vs v2 on walk-forward CV
	$(PY) -m src.explain.improve

all:  ## data -> features -> train -> evaluate -> explain -> drift -> gate
	$(PY) -m src.pipeline --steps all

app:  ## dashboard + API on http://localhost:8000
	$(PY) -m uvicorn src.api.main:app --port 8000

api:  ## same service with auto-reload (development)
	$(PY) -m uvicorn src.api.main:app --reload

docker:  ## build + start API (:8000) and UI (:8501) containers
	docker compose up --build

mlflow:  ## MLflow UI on :5000 (experiments, runs, model registry)
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

test:  ## run unit tests
	$(PY) -m pytest -q

lint:  ## ruff check
	$(PY) -m ruff check .

format:  ## ruff auto-fix + format
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

clean:  ## remove regenerated files (keeps raw data + committed models)
	rm -rf data/interim/*.parquet data/processed/*.parquet .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
