"""Leakage tests for feature building (docs/03 "Leakage tests").

The central test: take a synthetic multi-item dataset, scramble EVERY price after a cut-off
date t0 (all items, all markets), rebuild, and require that every feature on or before t0 is
bit-for-bit identical. If any feature secretly peeks at the future - a centred rolling window,
a negative shift, a cross-item statistic over the whole column - this test fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features.build import (
    _days_since_last,
    build_features,
    feature_columns,
    feature_registry,
    write_dictionary,
)
from src.features.calendar import calendar_features

PRICE_COLS = ["price_dmb_wh", "price_pet_wh", "price_dmb_rt", "price_target"]
ITEMS = ["Beans", "Carrot", "Tomato"]  # 2 up-country + 1 low-country


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _synthetic(seed: int = 0, start="2025-01-01", periods=160) -> pd.DataFrame:
    """Random-walk prices on business days for 3 items, with a few gaps and spikes."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=periods)
    rows = []
    for item in ITEMS:
        p = 100 * np.exp(np.cumsum(rng.normal(0, 0.08, periods)))
        p[rng.choice(periods, 5, replace=False)] *= 1.9  # occasional spikes
        for d, v in zip(dates, p, strict=True):
            rows.append(
                {
                    "date": d,
                    "item": item,
                    "price_dmb_wh": v,
                    "price_target": v,
                    "price_pet_wh": v * 1.1,
                    "price_dmb_rt": v * 1.4,
                    "is_imputed": 0,
                }
            )
    df = pd.DataFrame(rows)
    df.loc[df.sample(frac=0.03, random_state=seed).index, PRICE_COLS] = np.nan
    return df


def test_features_never_see_the_future(cfg):
    clean = _synthetic()
    t0 = clean["date"].sort_values().unique()[100]
    future = clean["date"] > t0

    scrambled = clean.copy()
    rng = np.random.default_rng(99)
    for col in PRICE_COLS:
        scrambled.loc[future, col] = rng.uniform(1, 5000, future.sum())
    scrambled.loc[future, "is_imputed"] = 1

    a = build_features(clean, cfg)
    b = build_features(scrambled, cfg)
    cols = feature_columns(cfg)
    past_a = a[a["date"] <= t0].reset_index(drop=True)
    past_b = b[b["date"] <= t0].reset_index(drop=True)

    pd.testing.assert_frame_equal(past_a[cols], past_b[cols])  # features: unchanged
    pd.testing.assert_series_equal(past_a["m_t"], past_b["m_t"])  # reference level too
    # ...but labels near t0 look past it, so they MUST change (the test can detect a difference)
    assert not past_a["y_ratio"].tail(len(ITEMS) * 3).equals(past_b["y_ratio"].tail(len(ITEMS) * 3))


def test_label_changes_when_future_price_changes(cfg):
    clean = _synthetic(seed=1)
    a = build_features(clean, cfg)
    h = cfg.targets.horizon
    dates = clean["date"].sort_values().unique()
    t, t_plus_h = dates[60], dates[60 + h]
    bumped = clean.copy()
    bumped.loc[(bumped["date"] == t_plus_h) & (bumped["item"] == "Beans"), "price_target"] *= 3
    b = build_features(bumped, cfg)
    row = lambda d: (d["date"] == t) & (d["item"] == "Beans")  # noqa: E731
    assert a.loc[row(a), "y_ratio"].item() != b.loc[row(b), "y_ratio"].item()


def test_days_since_last_spike_uses_only_resolved_labels(cfg):
    h = cfg.targets.horizon
    # one spike label on row 3: it needs p_(3+h), so it is only known from row 3+h onwards
    labels = pd.Series([0.0] * 20)
    labels[3] = 1.0
    known = labels.shift(h) == 1
    since = _days_since_last(known)
    assert since[: 3 + h].isna().all()  # not yet known -> no "recent spike" information
    assert since[3 + h] == 0
    assert since[3 + h + 4] == 4


def test_basket_ratio_excludes_own_item(cfg):
    clean = _synthetic(seed=2)
    a = build_features(clean, cfg)
    t = clean["date"].sort_values().unique()[80]
    bumped = clean.copy()
    bumped.loc[(bumped["date"] == t) & (bumped["item"] == "Tomato"), "price_dmb_wh"] *= 4
    b = build_features(bumped, cfg)
    sel = lambda d, i: d.loc[(d["date"] == t) & (d["item"] == i), "basket_ratio"].item()  # noqa: E731
    assert sel(a, "Tomato") == sel(b, "Tomato")  # own shock must not move own basket
    assert sel(a, "Beans") != sel(b, "Beans")  # but it does move the others' basket


def test_calendar_features(cfg):
    dates = pd.DatetimeIndex(
        pd.to_datetime(["2025-04-10", "2025-06-15", "2025-12-20", "2026-01-03", "2025-05-12"])
    )
    cal = calendar_features(dates, cfg).set_index("date")
    assert cal.loc["2025-04-10", "is_festival_window"] == 1  # New Year season
    assert cal.loc["2025-06-15", "is_festival_window"] == 0
    assert cal.loc["2026-01-03", "is_festival_window"] == 1  # window wraps the year end
    assert cal.loc["2025-05-12", "days_to_next_poya"] == 0  # Vesak Poya 2025-05-12
    assert cal.loc["2025-12-20", "season"] == "Maha" and cal.loc["2025-06-15", "season"] == "Yala"
    assert cal.loc["2025-12-20", "post_ditwah"] == 1


def test_no_target_or_future_column_is_a_feature(cfg):
    cols = set(feature_columns(cfg))
    assert not cols & {"y_ratio", "y_spike", "p_future", "price_target", "split", "post_ditwah"}


def test_dictionary_documents_every_feature(cfg):
    df = build_features(_synthetic(seed=3), cfg)
    md = write_dictionary(df, cfg)
    assert all(f"`{f.name}`" in md for f in feature_registry(cfg))


def test_weather_features_are_gated(cfg):
    on = cfg.model_copy(update={"features": cfg.features.model_copy(update={"use_weather": True})})
    with pytest.raises(NotImplementedError, match="gated"):
        feature_registry(on)


# Leakage test 3 in docs/03 (scalers/imputers/climatology fit on Train only) applies to model
# preprocessing, which is built in T5 - its test lives in tests/test_baselines.py.
