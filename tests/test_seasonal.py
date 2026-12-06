"""Tests for the seasonal outlook (src/seasonal.py): analogue days, calendar overwrite, windows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.seasonal import (
    _doy_distance,
    key_events,
    predict_analogues,
    target_days,
    watch_windows,
    weekly,
)


class _Stub:
    """Fake classifier: probability depends ONLY on the calendar month (to expose overwriting)."""

    features = ["month", "days_to_next_holiday", "price_signal"]

    def predict(self, df):
        return np.where(df["month"] == 5, 0.5, 0.1) + 0.0 * df["price_signal"]


def _feats():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2018-01-01", "2022-12-31")
    return pd.DataFrame(
        {
            "date": np.tile(dates, 1),
            "item": "Beans",
            "m_t": 100.0,
            "month": dates.month,
            "days_to_next_holiday": 3.0,
            "price_signal": rng.normal(size=len(dates)),
        }
    )


def _cal(day, **vals):
    return pd.DataFrame(
        {"date": [pd.Timestamp(day)], "month": [5], "days_to_next_holiday": [vals.get("d", 7.0)]}
    )


def test_circular_day_of_year_distance():
    assert _doy_distance(np.array([1, 360]), 365).tolist() == [1, 5]  # wraps around New Year


def test_calendar_is_overwritten_with_the_target_days_values():
    # analogue days around 15 Jan are in January in the data; the target says month = 5
    out = predict_analogues(
        _Stub(), _feats(), _cal("2027-01-15"), ["Beans"], window=10, n_states=30, seed=1
    )
    assert out["mean"].iloc[0] == pytest.approx(
        0.5
    )  # model saw month=5, not the analogue's own month


def test_unknown_future_calendar_value_keeps_the_analogues_own():
    cal = _cal("2027-01-15")
    cal["days_to_next_holiday"] = np.nan  # e.g. next holiday not published
    f = _feats()

    class _Spy(_Stub):
        seen = None

        def predict(self, df):
            _Spy.seen = df["days_to_next_holiday"].copy()
            return super().predict(df)

    predict_analogues(_Spy(), f, cal, ["Beans"], window=10, n_states=30, seed=1)
    assert (_Spy.seen == 3.0).all() and _Spy.seen.notna().all()  # kept, not NaN


def test_cutoff_excludes_later_analogue_days():
    f = _feats()
    f.loc[f["date"] >= "2022-01-01", "price_signal"] = 999.0

    class _Spy(_Stub):
        seen = None

        def predict(self, df):
            _Spy.seen = df["price_signal"].copy()
            return super().predict(df)

    predict_analogues(
        _Spy(), f, _cal("2027-01-15"), ["Beans"], 10, 200, 1, cutoff=pd.Timestamp("2021-12-31")
    )
    assert (_Spy.seen < 900).all()  # nothing from 2022 leaked into the analogue pool


def test_target_days_are_weekdays_and_events_use_the_target_year():
    d = target_days(2027)
    assert d.dayofweek.max() <= 4 and len(d) == 261
    ev = {e["label"]: e["date"] for e in key_events(2027)}
    assert ev["Vesak"] == pd.Timestamp("2027-05-19") and ev["New Year"].year == 2027


def test_watch_windows_find_the_hot_run_and_merge_one_week_gaps():
    starts = pd.date_range("2027-01-04", periods=12, freq="7D")
    mean = np.array(
        [0.1, 0.1, 0.1, 0.4, 0.4, 0.1, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1]
    )  # hot, hot, dip, hot -> one window
    wk = pd.DataFrame({"start": starts, "mean": mean, "p25": mean - 0.05, "p75": mean + 0.05})
    cal = pd.DataFrame({"date": pd.bdate_range("2027-01-04", periods=60), "monsoon_period": "NEM"})
    w = watch_windows(wk, 1.3, [{"label": "Vesak", "date": "2027-01-28"}], cal)
    assert len(w) == 1 and w[0]["start"] == starts[3] and w[0]["end"] >= starts[6]
    assert w[0]["events"] == ["Vesak"] and w[0]["monsoon"] == "north-east monsoon"
    assert w[0]["vs_average"] > 1.3


def test_weekly_averages_daily_values():
    daily = pd.DataFrame(
        {"date": pd.bdate_range("2027-01-04", periods=10), "mean": 0.2, "p25": 0.1, "p75": 0.3}
    )
    wk = weekly(daily)
    assert len(wk) == 2 and wk["mean"].eq(0.2).all()
