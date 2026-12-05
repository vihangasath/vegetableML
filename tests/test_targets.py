"""Leakage-sensitive tests for cleaning, targets and splits (task T3).

Pattern used throughout: build a tiny synthetic series where the right answer is known by hand,
then *perturb the future* and check that only the things allowed to change, change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.clean import ffill_short_gaps, fix_outliers, to_grid
from src.features.targets import assign_splits, choose_threshold, make_targets

H, W, MP, THR = 2, 3, 3, 1.5


def _clean(prices: dict[str, list[float]]) -> pd.DataFrame:
    """Synthetic clean table: business days x items, filled == target price (no gaps)."""
    n = len(next(iter(prices.values())))
    dates = pd.bdate_range("2020-01-01", periods=n)
    rows = [
        {"date": d, "item": item, "price_dmb_wh": p, "price_target": p}
        for item, ps in prices.items()
        for d, p in zip(dates, ps, strict=True)
    ]
    return pd.DataFrame(rows)


# ---------- cleaning ----------


def test_ffill_fills_short_gaps_only():
    s = pd.Series([1, np.nan, np.nan, 2, np.nan, np.nan, np.nan, 3], dtype=float)
    filled, imputed = ffill_short_gaps(s, max_days=2)
    # gap of 2 -> filled with 1; gap of 3 -> left entirely NA (not partially filled)
    assert filled.tolist()[:4] == [1, 1, 1, 2]
    assert filled[4:7].isna().all()
    assert imputed.tolist() == [0, 1, 1, 0, 0, 0, 0, 0]


def test_ffill_never_fills_before_first_observation():
    s = pd.Series([np.nan, 5, 6], dtype=float)
    filled, imputed = ffill_short_gaps(s, max_days=2)
    assert np.isnan(filled[0]) and imputed[0] == 0


def test_grid_has_row_for_every_trading_day_even_when_price_missing():
    long = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-03"]),
            "item": "A",
            "type": "Wholesale",
            "market": "Dambulla",
            "price": [10.0, 12.0],
        }
    )
    days = pd.DatetimeIndex(pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]))
    grid = to_grid(long, days, ["A"])
    assert len(grid) == 3 and np.isnan(grid["price_dmb_wh"].iloc[1])


def test_outlier_fix_sets_na_and_logs():
    days = pd.bdate_range("2020-01-01", periods=5)
    idx = pd.MultiIndex.from_product([days, ["A"]], names=["date", "item"])
    grid = pd.DataFrame(
        {"price_dmb_wh": [100, 100, 900, 100, 100], "price_pet_wh": 100.0, "price_dmb_rt": 100.0},
        index=idx,
        dtype=float,
    )
    fixed, log = fix_outliers(grid, 3.0)
    assert np.isnan(fixed["price_dmb_wh"].iloc[2])
    assert len(log) == 1 and log.iloc[0]["value"] == 900


# ---------- targets ----------


def test_targets_match_hand_computation():
    p = [100, 110, 120, 130, 200, 90]
    df = make_targets(_clean({"A": p}), H, W, MP, THR)
    # t=2: m_t = median(100,110,120)=110, p_{t+2}=200 -> ratio 1.818 -> spike
    row = df.iloc[2]
    assert row["m_t"] == 110
    assert row["y_ratio"] == pytest.approx(np.log(200 / 110))
    assert row["y_spike"] == 1.0
    # t=3: m_t = median(110,120,130)=120, p_{t+2}=90 -> no spike
    assert df.iloc[3]["y_spike"] == 0.0
    # first W-1 rows: not enough history -> m_t NaN -> label NaN (dropped later, never 0)
    assert df.iloc[:2]["y_spike"].isna().all()
    # last H rows: no future price -> NaN label
    assert df.iloc[-H:]["y_ratio"].isna().all()


def test_changing_future_price_changes_label_but_not_reference():
    base = [100, 110, 120, 130, 140, 150]
    a = make_targets(_clean({"A": base}), H, W, MP, THR)
    bumped = base.copy()
    bumped[4] = 999  # the price at t+2 for t=2
    b = make_targets(_clean({"A": bumped}), H, W, MP, THR)
    assert a.iloc[2]["y_ratio"] != b.iloc[2]["y_ratio"]  # label depends on p_{t+h}
    assert a.iloc[2]["m_t"] == b.iloc[2]["m_t"]  # reference level must NOT see the future
    assert a.iloc[2]["p_t"] == b.iloc[2]["p_t"]


def test_label_uses_unfilled_price():
    c = _clean({"A": [100, 100, 100, 100, 100, 100]})
    c.loc[4, "price_target"] = np.nan  # future price was missing (filled copy says 100)
    df = make_targets(c, H, W, MP, THR)
    assert np.isnan(df.iloc[2]["y_ratio"])  # no invented label


def test_shift_does_not_cross_items():
    df = make_targets(_clean({"A": [1, 1, 1, 1], "B": [9, 9, 9, 9]}), H, W, 1, THR)
    a = df[df["item"] == "A"]
    assert a["p_future"].iloc[-H:].isna().all()  # A's last rows must not borrow B's prices


# ---------- splits + embargo ----------


def test_embargo_prevents_labels_crossing_block_boundaries():
    cfg = load_config()
    days = pd.bdate_range("2025-05-01", "2025-12-31")
    df = pd.DataFrame({"date": days, "item": "A"})
    split = assign_splits(df, cfg)
    h = cfg.targets.horizon
    label_day = pd.Series(days).shift(-h)

    for block, end in [("train", cfg.splits.train_end), ("calib", cfg.splits.calib_end)]:
        rows = split == block
        # every labelled row's future date stays inside its own block
        assert (label_day[rows.to_numpy()] <= pd.Timestamp(end)).all()
        # and exactly h trading days before each boundary are embargoed
        last_days = days[days <= pd.Timestamp(end)][-h:]
        assert (split[df["date"].isin(last_days)] == "embargo").all()

    assert set(split) <= {"train", "calib", "test", "embargo", "none"}


def test_splits_are_chronological():
    cfg = load_config()
    days = pd.bdate_range("2024-01-01", "2026-06-12")
    split = assign_splits(pd.DataFrame({"date": days}), cfg)
    order = {"train": 0, "calib": 1, "test": 2}
    ranks = [order[s] for s in split if s in order]
    assert ranks == sorted(ranks)  # train always before calib before test


# ---------- threshold choice ----------


def test_choose_threshold_keeps_default_when_in_range():
    assert choose_threshold({1.2: 0.3, 1.3: 0.15, 1.5: 0.08}, 0.08, 0.20, 1.3) == 1.3


def test_choose_threshold_moves_when_default_out_of_range():
    assert choose_threshold({1.2: 0.32, 1.3: 0.26, 1.5: 0.17}, 0.08, 0.20, 1.3) == 1.5
