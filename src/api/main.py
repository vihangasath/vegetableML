"""FastAPI service (task T10, docs/08). Run: ``make api`` then open http://localhost:8000/docs.

All endpoints answer from frozen artifacts (models/ + reports/); nothing is fetched at runtime.
"""

from __future__ import annotations

import datetime as dt
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.api import dashboard
from src.api.deps import get_predictor
from src.config import ROOT
from src.serving import PredictionError, Predictor

app = FastAPI(
    title="Dambulla vegetable price spike early warning",
    description="1-week-ahead spike risk + price forecast with conformal intervals, "
    "explained by an Explainable Boosting Machine.",
    version="1.0",
)


# ------------------------------------------------------------------ schemas


class Query(BaseModel):
    item: str = Field(examples=["Beans"])
    date: dt.date = Field(examples=["2026-01-05"])


class ExplainQuery(Query):
    target: Literal["spike", "price"] = "spike"


class WhatIfQuery(Query):
    overrides: dict[str, float | int | str] = Field(
        examples=[{"r_lag_0": 0.3, "days_to_next_holiday": 3}]
    )
    target: Literal["spike", "price"] = "spike"


class Health(BaseModel):
    status: str
    model_version: str | None
    data_sha256: str | None
    git_commit: str | None
    train_period: list[str] | None
    test_period: list[str] | None


class Prediction(BaseModel):
    item: str
    date: str
    price_today: float
    median_ref: float
    spike_line: float
    spike_probability: float
    spike_flag: bool
    risk_band: str
    threshold: float
    price_forecast: float
    interval_80: list[float]
    interval_90: list[float]
    actual_future_price: float | None


class Contribution(BaseModel):
    term: str
    value: str
    contribution: float


class Explanation(BaseModel):
    target: str
    intercept: float
    contributions: list[Contribution]
    raw_score: float
    prediction: float
    reasons: list[str]


class WhatIf(BaseModel):
    base_prediction: float
    new_prediction: float
    delta_by_term: dict[str, float]


def _guard(fn, *args):
    try:
        return fn(*args)
    except PredictionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ------------------------------------------------------------------ endpoints


@app.get("/health", response_model=Health)
def health(p: Predictor = Depends(get_predictor)):
    return p.health()


@app.get("/items", response_model=list[str])
def items(p: Predictor = Depends(get_predictor)):
    return p.items


@app.post("/predict", response_model=Prediction)
def predict(q: Query, p: Predictor = Depends(get_predictor)):
    return _guard(p.predict, q.item, q.date)


@app.post("/explain", response_model=Explanation)
def explain(q: ExplainQuery, p: Predictor = Depends(get_predictor)):
    return _guard(p.explain, q.item, q.date, q.target)


@app.post("/whatif", response_model=WhatIf)
def whatif(q: WhatIfQuery, p: Predictor = Depends(get_predictor)):
    return _guard(p.whatif, q.item, q.date, q.overrides, q.target)


@app.get("/metrics")
def metrics(p: Predictor = Depends(get_predictor)):
    return p.metrics()


# ------------------------------------------------------------------ web dashboard

app.include_router(dashboard.router)
_static = dashboard.static_dir()
app.mount("/static", StaticFiles(directory=_static), name="static")
if (ROOT / "reports/figures").exists():
    app.mount("/figures", StaticFiles(directory=ROOT / "reports/figures"), name="figures")


@app.get("/", include_in_schema=False)
def dashboard_page():
    return FileResponse(_static / "index.html")


@app.get("/drift-report", include_in_schema=False)
def drift_report():
    path = ROOT / "reports/drift.html"
    if not path.exists():
        raise HTTPException(404, "run `make drift` first")
    return FileResponse(path)
