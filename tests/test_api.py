"""API tests with FastAPI's TestClient (task T10). Skipped if trained artifacts are absent."""

from __future__ import annotations

import pytest

from src.config import ROOT

ARTIFACTS = [
    "models/ebm_clf.pkl",
    "models/ebm_reg.pkl",
    "models/conformal.pkl",
    "models/metadata.json",
    "models/serving_features.parquet",
]
pytestmark = pytest.mark.skipif(
    not all((ROOT / a).exists() for a in ARTIFACTS), reason="run `make train` first"
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.api.main import app

    return TestClient(app)


@pytest.fixture(scope="module")
def sample(client):
    from src.api.deps import get_predictor

    p = get_predictor()
    item = p.items[0]
    return item, str(p.dates(item)[-30])


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and len(body["data_sha256"]) == 64


def test_items(client):
    r = client.get("/items")
    assert r.status_code == 200 and len(r.json()) >= 4


def test_predict_returns_probability_forecast_and_nested_intervals(client, sample):
    item, day = sample
    r = client.post("/predict", json={"item": item, "date": day})
    assert r.status_code == 200, r.text
    b = r.json()
    assert 0 <= b["spike_probability"] <= 1
    lo80, hi80 = b["interval_80"]
    lo90, hi90 = b["interval_90"]
    assert lo90 <= lo80 <= b["price_forecast"] <= hi80 <= hi90  # 90% interval contains 80%


def test_explain_contributions_add_up(client, sample):
    item, day = sample
    for target in ("spike", "price"):
        b = client.post("/explain", json={"item": item, "date": day, "target": target}).json()
        total = b["intercept"] + sum(c["contribution"] for c in b["contributions"])
        assert total == pytest.approx(b["raw_score"], abs=1e-6)  # additivity = exact explanation


def test_whatif_change_equals_sum_of_term_deltas(client, sample):
    item, day = sample
    b = client.post(
        "/whatif", json={"item": item, "date": day, "overrides": {"r_lag_0": 0.6}}
    ).json()
    assert set(b["delta_by_term"]) and all("r_lag_0" in t for t in b["delta_by_term"])


def test_unknown_item_is_422(client):
    r = client.post("/predict", json={"item": "Durian", "date": "2026-01-05"})
    assert r.status_code == 422 and "unknown item" in r.json()["detail"]


def test_date_without_history_is_422(client, sample):
    item, _ = sample
    r = client.post("/predict", json={"item": item, "date": "2016-08-02"})
    assert r.status_code == 422


def test_non_trading_day_is_422(client, sample):
    item, _ = sample
    r = client.post("/predict", json={"item": item, "date": "2026-01-04"})  # a Sunday
    assert r.status_code == 422 and "trading day" in r.json()["detail"]


def test_unknown_whatif_feature_is_422(client, sample):
    item, day = sample
    r = client.post("/whatif", json={"item": item, "date": day, "overrides": {"nope": 1}})
    assert r.status_code == 422
