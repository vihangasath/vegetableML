"""Tests for the web dashboard: static files and the /api/* data endpoints.

Skipped if trained artifacts are absent (run `make all` first).
"""

from __future__ import annotations

import pytest

from src.config import ROOT
from src.features.labels import feature_kind, model_label, term_label

ARTIFACTS = [
    "models/ebm_clf.pkl",
    "models/metadata.json",
    "models/serving_features.parquet",
    "reports/predictions_test.parquet",
    "reports/metrics.json",
    "reports/curves.json",
    "reports/seasonal_outlook.json",
]
needs_artifacts = pytest.mark.skipif(
    not all((ROOT / a).exists() for a in ARTIFACTS), reason="run `make all` first"
)


def test_labels_translate_terms_and_models():
    assert term_label("r_lag_0") == "Price today vs 4-week median"
    assert term_label("r_lag_0 & item") == "Price today vs 4-week median × Vegetable"
    assert feature_kind("days_to_next_holiday") == "days"
    assert model_label("random_forest_clf") == "Random forest"
    assert model_label("ebm") == "EBM"


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.api.main import app

    return TestClient(app)


@pytest.fixture(scope="module")
def ctx(client):
    return client.get("/api/context").json()


@needs_artifacts
def test_index_and_static_assets_are_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Spike Watch" in r.text
    for path in [
        "/static/app.css",
        "/static/js/main.js",
        "/static/js/lib.js",
        "/static/vendor/plotly.min.js",
    ]:
        assert client.get(path).status_code == 200, path
    for page in [
        "overview",
        "nextyear",
        "explain",
        "record",
        "insights",
        "performance",
        "monitoring",
        "about",
    ]:
        assert client.get(f"/static/js/pages/{page}.js").status_code == 200, page


@needs_artifacts
def test_context_describes_items_dates_and_labels(ctx):
    assert [i["name"] for i in ctx["items"]] == sorted(i["name"] for i in ctx["items"])
    assert len(ctx["items"]) >= 4 and all(i["sinhala"] for i in ctx["items"])
    assert ctx["all_dates"] == sorted(ctx["all_dates"])
    assert ctx["latest_date"] == ctx["all_dates"][-1]
    assert set(ctx["test_dates"]) <= set(ctx["all_dates"])
    assert ctx["feature_labels"]["r_lag_0"]["kind"] == "logratio"


@needs_artifacts
def test_outlook_ranks_items_by_risk_with_consistent_ratios(client, ctx):
    r = client.get("/api/outlook", params={"date": ctx["latest_date"]})
    assert r.status_code == 200 and "NaN" not in r.text  # JSON must be strictly valid
    rows = r.json()["rows"]
    probs = [x["spike_probability"] for x in rows]
    assert probs == sorted(probs, reverse=True)
    for x in rows:
        assert (
            x["ratio_lo90"]
            <= x["ratio_lo80"]
            <= x["ratio_forecast"]
            <= x["ratio_hi80"]
            <= x["ratio_hi90"]
        )
        assert x["ratio_today"] == pytest.approx(x["price_today"] / x["median_ref"])


@needs_artifacts
def test_outlook_rejects_a_non_trading_day(client):
    assert client.get("/api/outlook", params={"date": "2026-01-04"}).status_code == 422  # a Sunday


@needs_artifacts
def test_item_detail_has_history_and_sorted_drivers(client, ctx):
    r = client.get("/api/item", params={"item": "Beans", "date": ctx["test_dates"][10]}).json()
    h = r["history"]
    assert len(h["date"]) == len(h["price"]) == len(h["median"]) > 30
    sizes = [abs(d["contribution"]) for d in r["drivers"]]
    assert sizes == sorted(sizes, reverse=True)
    assert r["target_date"] > r["date"] and r["drivers"][0]["label"]


@needs_artifacts
def test_item_detail_errors_are_422_not_500(client):
    assert (
        client.get("/api/item", params={"item": "Durian", "date": "2026-01-05"}).status_code == 422
    )


@needs_artifacts
def test_whatif_features_bracket_the_current_value(client, ctx):
    rows = client.get(
        "/api/features", params={"item": "Tomato", "date": ctx["test_dates"][5]}
    ).json()
    assert {"r_lag_0", "vol_20"} <= {f["name"] for f in rows}
    assert all(f["min"] <= f["current"] <= f["max"] for f in rows)


@needs_artifacts
def test_timeline_counts_are_consistent(client):
    t = client.get("/api/timeline").json()
    assert "NaN" not in client.get("/api/timeline").text
    for item, s in t["summary"].items():
        assert s["caught"] + s["false_alarms"] == s["warnings"], item
        assert s["caught"] <= s["spikes"]
        n = len(t["items"][item]["date"])
        assert all(len(v) == n for v in t["items"][item].values())


@needs_artifacts
@pytest.mark.parametrize("task", ["clf", "reg"])
def test_insights_and_shape_functions(client, task):
    i = client.get("/api/insights", params={"task": task}).json()
    assert i["importance"][0]["importance"] >= i["importance"][-1]["importance"]
    assert i["importance"][0]["label"] and i["shape_terms"]
    term = i["shape_terms"][0]["term"]
    s = client.get("/api/shape", params={"task": task, "term": term}).json()
    assert len(s["score"]) == len(s["lower"]) == len(s["upper"])
    assert all(v is not None for v in s["score"])  # no NaN/None leaks into the chart data


@needs_artifacts
def test_shape_endpoint_rejects_path_traversal_and_unknown_terms(client):
    assert (
        client.get("/api/shape", params={"task": "clf", "term": "../metadata"}).status_code == 422
    )
    assert client.get("/api/shape", params={"task": "clf", "term": "nope"}).status_code == 404
    assert client.get("/api/insights", params={"task": "bad"}).status_code == 422


@needs_artifacts
def test_performance_payload_has_models_curves_and_gate(client):
    p = client.get("/api/performance").json()
    assert p["classification"]["ebm_clf"]["label"] == "EBM"
    assert 0 < p["classification"]["ebm_clf"]["pr_auc"] < 1
    assert p["gate"]["passed"] is True
    assert p["curves"]["models"]["ebm_clf"]["pr"]["recall"]
    assert p["cv_classification"] and p["cv_regression"]


@needs_artifacts
def test_monitoring_payload(client):
    m = client.get("/api/monitoring").json()
    assert m["policy"] and all(isinstance(r["retrain"], bool) for r in m["policy"])
    rc = m["rolling_coverage"]
    assert len(rc["date"]) == len(rc["static"]) == len(rc["adaptive"])
    assert client.get("/drift-report").status_code == 200


@needs_artifacts
def test_about_includes_model_card_and_decisions(client):
    a = client.get("/api/about").json()
    assert "Model card" in a["model_card"] and "Decisions log" in a["decisions"]
    assert len(a["meta"]["data_sha256"]) == 64


@needs_artifacts
def test_seasonal_outlook_payload_is_complete_and_sensible(client, ctx):
    o = client.get("/api/seasonal").json()
    assert o["year"] > int(ctx["latest_date"][:4])  # it is about a FUTURE year
    assert o["data_end"] == ctx["latest_date"] or o["data_end"] >= ctx["latest_date"]
    assert {e["label"] for e in o["events"]} >= {"New Year", "Vesak"}
    assert set(o["items"]) == {i["name"] for i in ctx["items"]}
    for name, it in o["items"].items():
        w = it["weekly"]
        assert len(w["start"]) == len(w["mean"]) == len(w["p25"]) == len(w["p75"]) >= 50, name
        assert all(0 <= m <= 1 for m in w["mean"]) and all(
            lo <= hi for lo, hi in zip(w["p25"], w["p75"], strict=True)
        )
        assert [m["month"] for m in it["months"]] == list(range(1, 13))
        for win in it["windows"]:
            assert (
                win["start"] < win["end"] and win["vs_average"] >= o["method"]["watch_ratio"] - 1e-9
            )
    assert 0 <= o["backtest"]["predicted_rate"] <= 1 and o["backtest"]["pairs"] > 10
    assert "NaN" not in client.get("/api/seasonal").text
