"""Tests for CV folds, metrics, baselines preprocessing and conformal intervals (T5-T7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.evaluation.cv import label_dates, walk_forward_folds
from src.evaluation.metrics import (
    classification_metrics,
    event_metrics,
    expected_calibration_error,
    interval_metrics,
    regression_metrics,
)
from src.models.baselines import SklearnModel, add_seasonal_naive
from src.models.conformal import adaptive_intervals, conformal_quantile, fit_split_conformal


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _frame(start="2016-08-01", end="2025-05-31", items=("A", "B")) -> pd.DataFrame:
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(0)
    rows = [
        {
            "date": d,
            "item": i,
            "split": "train",
            "y_spike": float(rng.random() < 0.2),
            "y_ratio": rng.normal(0, 0.2),
        }
        for d in dates
        for i in items
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- CV


def test_folds_are_chronological_with_embargo(cfg):
    df = _frame()
    h = cfg.targets.horizon
    lab = label_dates(df["date"], h)
    folds = walk_forward_folds(df, cfg)
    assert len(folds) == cfg.cv.n_folds
    for f in folds:
        # no training label may look into the validation window
        assert (lab[f.train_idx] < f.val_start).all()
        assert df.loc[f.train_idx, "date"].max() < f.val_start
        # all items of a validation date are in the same fold
        val_dates = df.loc[f.val_idx, "date"]
        assert set(df[df["date"].isin(val_dates)].index) == set(f.val_idx)
    # expanding window: each fold trains on at least as much data as the previous one
    sizes = [len(f.train_idx) for f in folds]
    assert sizes == sorted(sizes)


def test_last_fold_ends_at_train_end(cfg):
    folds = walk_forward_folds(_frame(), cfg)
    assert folds[-1].val_end == pd.Timestamp(cfg.splits.train_end)


# ---------------------------------------------------------------- metrics


def test_perfect_classifier_metrics():
    y = np.array([0, 0, 1, 1])
    m = classification_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1]))
    assert m["pr_auc"] == 1 and m["roc_auc"] == 1 and m["f1"] == 1 and m["mcc"] == 1


def test_ece_zero_when_calibrated():
    y = np.array([0] * 8 + [1] * 2)
    assert expected_calibration_error(y, np.full(10, 0.2)) == pytest.approx(0.0)


def test_mase_below_one_iff_better_than_persistence():
    y = np.array([0.1, -0.2, 0.3])
    naive = np.zeros(3)
    m_good = regression_metrics(y, y * 0.9, np.ones(3) * 100, np.ones(3) * 100, naive)
    m_bad = regression_metrics(y, -y, np.ones(3) * 100, np.ones(3) * 100, naive)
    assert m_good["mase"] < 1 < m_bad["mase"]


def test_event_metrics_count_caught_events():
    dates = pd.bdate_range("2025-01-01", periods=20)
    y = np.zeros(20, int)
    y[10:13] = 1  # one event starting at row 10
    pred = np.zeros(20, int)
    pred[7] = 1  # warning 3 rows before the event's first decision row
    f = pd.DataFrame({"date": dates, "item": "A", "y_spike": y, "pred": pred})
    m = event_metrics(f, horizon=5)
    assert m["n_events"] == 1 and m["event_recall"] == 1.0
    assert m["median_lead_days"] == (10 + 5) - 7


def test_interval_metrics_coverage_and_winkler():
    m = interval_metrics(np.array([0.0, 2.0]), np.array([-1, -1]), np.array([1, 1]), alpha=0.2)
    assert m["coverage"] == 0.5
    assert m["winkler"] == pytest.approx(2 + 0.5 * (2 / 0.2) * 1)


# ---------------------------------------------------------------- baselines


def test_preprocessing_is_fit_on_training_rows_only():
    """docs/03 leakage test 3: imputer medians / scaler means come from Train rows only."""
    train = pd.DataFrame(
        {"x": [1.0, 2.0, np.nan, 3.0], "item": ["A", "B", "A", "B"], "y_spike": [0, 1, 0, 1]}
    )
    test = pd.DataFrame({"x": [1000.0, np.nan], "item": ["A", "C"]})
    from sklearn.linear_model import LogisticRegression

    m = SklearnModel("lr", "clf", LogisticRegression(), ["x", "item"]).fit(train, train["y_spike"])
    num = m.pipe.named_steps["prep"].named_transformers_["num"]
    assert num.named_steps["simpleimputer"].statistics_[0] == 2.0  # median of train only
    assert num.named_steps["standardscaler"].mean_[0] == pytest.approx(2.0)
    assert m.predict(test).shape == (2,)  # unseen item "C" handled (ignored), no crash


def test_seasonal_naive_uses_only_resolved_past_labels():
    dates = pd.bdate_range("2023-01-02", "2024-12-31")
    df = pd.DataFrame({"date": dates, "item": "A", "y_ratio": np.arange(len(dates), dtype=float)})
    out = add_seasonal_naive(df)
    ok = out["sn_ratio"].notna()
    src_dates = out.loc[ok, "date"] - pd.Timedelta(days=364)
    looked_up = out.loc[ok, "sn_ratio"].map(dict(zip(df["y_ratio"], df["date"], strict=True)))
    assert (looked_up <= src_dates).all()  # the source row is a year (or more) in the past
    assert out["sn_ratio"].iloc[:200].isna().all()  # first year has no history


# ---------------------------------------------------------------- conformal


def test_conformal_quantile_finite_sample_correction():
    r = np.arange(1, 11, dtype=float)  # n = 10, alpha = 0.2 -> ceil(11 * 0.8) / 10 = 0.9
    assert conformal_quantile(r, 0.2) == 9.0


class _Const:
    features = ["x"]

    def predict(self, df):
        return np.zeros(len(df))


def test_split_conformal_reaches_nominal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(1)
    cal = pd.DataFrame({"y_ratio": rng.normal(0, 1, 2000)})
    new = rng.normal(0, 1, 5000)
    conf = fit_split_conformal(_Const(), cal, [0.2, 0.1])
    for a in (0.2, 0.1):
        cov = np.mean(np.abs(new) <= conf["q"][a])
        assert abs(cov - (1 - a)) < 0.02


def test_aci_widens_intervals_after_misses():
    rng = np.random.default_rng(2)
    conf = fit_split_conformal(_Const(), pd.DataFrame({"y_ratio": rng.normal(0, 1, 500)}), [0.2])
    dates = pd.bdate_range("2025-01-01", periods=120)
    shifted = pd.DataFrame({"date": dates, "y_ratio": rng.normal(0, 3, 120)})  # 3x more noise
    out = adaptive_intervals(shifted, np.zeros(120), conf, alpha=0.2, gamma=0.02, horizon=5)
    width = out["hi"] - out["lo"]
    assert width.iloc[-10:].mean() > width.iloc[:10].mean()  # adapted to the drift
    assert out["alpha_t"].iloc[:5].eq(0.2).all()  # no feedback before labels resolve
