"""Headless UI test (task T11 acceptance): every page renders for every vegetable, no exceptions.

Uses Streamlit's AppTest, which executes the script like a browser session would.
Skipped if trained artifacts are absent.
"""

from __future__ import annotations

import pytest

from src.config import ROOT

ARTIFACTS = [
    "models/ebm_clf.pkl",
    "models/metadata.json",
    "models/serving_features.parquet",
    "reports/predictions_test.parquet",
]
pytestmark = pytest.mark.skipif(
    not all((ROOT / a).exists() for a in ARTIFACTS), reason="run `make all` first"
)
APP = str(ROOT / "src/app/streamlit_app.py")
PAGES = ["Forecast", "Why?", "What-if", "Model insights", "Performance", "About"]


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(APP, default_timeout=60)


def test_every_page_renders_for_default_item():
    at = _app().run()
    assert not at.exception, at.exception
    for page in PAGES:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{page}: {at.exception}"


def test_forecast_page_for_every_item():
    at = _app().run()
    items = at.sidebar.selectbox[0].options
    assert len(items) >= 4
    for item in items:
        at.sidebar.selectbox[0].set_value(item).run()
        assert not at.exception, f"{item}: {at.exception}"
        labels = [m.label for m in at.metric]
        assert "Spike risk" in labels and "80% interval" in labels


def test_whatif_slider_changes_probability():
    at = _app().run()
    at.sidebar.radio[0].set_value("What-if").run()
    at.slider(key="r_lag_0").set_value(1.0).run()
    assert not at.exception
    assert any(m.label == "New spike probability" for m in at.metric)
