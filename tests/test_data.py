"""Tests for src/data/load.py and src/data/profile.py."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.load import (
    DataIntegrityError,
    expected_sha256,
    load_prices,
    sha256_of,
    tidy,
    verify_raw,
)
from src.data.profile import coverage_table, select_items, suspect_outliers, trading_days

# ---------- provenance ----------


def test_hash_mismatch_is_a_hard_error(tmp_path):
    data = tmp_path / "x.rda"
    data.write_bytes(b"original")
    src = tmp_path / "SOURCE.md"
    src.write_text(f"- **SHA-256:** {sha256_of(data)}\n")
    assert verify_raw(data, src) == sha256_of(data)

    data.write_bytes(b"tampered")  # someone edits the raw file
    with pytest.raises(DataIntegrityError, match="does not match"):
        verify_raw(data, src)


def test_missing_hash_line_is_an_error(tmp_path):
    src = tmp_path / "SOURCE.md"
    src.write_text("- **SHA-256:** TODO\n")
    with pytest.raises(DataIntegrityError):
        expected_sha256(src)


def test_real_dataset_loads_and_matches_documented_schema():
    df = load_prices(load_config())  # also verifies the committed file's SHA-256
    assert list(df.columns) == ["date", "item", "type", "market", "price"]
    assert df["date"].min() == pd.Timestamp("2016-08-01")
    assert df["date"].max() == pd.Timestamp("2026-06-12")  # constraint 3: no newer records
    assert set(df["market"]) == {"Dambulla", "Pettah"}
    assert set(df["type"]) == {"Wholesale", "Retail"}


def test_tidy_normalises_types_and_whitespace():
    raw = pd.DataFrame(
        {
            "Date": ["2020-01-02"],
            "Item": [" Beans "],
            "Type": ["Wholesale"],
            "Market": ["Dambulla "],
            "Price": ["150"],
        }
    )
    out = tidy(raw)
    assert out.loc[0, "item"] == "Beans" and out.loc[0, "market"] == "Dambulla"
    assert out["date"].dtype.kind == "M" and out["price"].dtype == float


# ---------- profiling ----------


def test_one_day_typo_is_flagged_but_real_spike_is_not():
    typo = pd.Series([100, 100, 1000, 100, 100], dtype=float)  # x10 for one day, reverts
    spike = pd.Series([100, 100, 400, 420, 410, 100], dtype=float)  # stays high -> real
    assert suspect_outliers(typo, 3.0).tolist() == [False, False, True, False, False]
    assert not suspect_outliers(spike, 3.0).any()


def test_outlier_check_skips_missing_neighbours():
    s = pd.Series([100, np.nan, 20, np.nan, 100], dtype=float)  # 20 vs observed neighbours 100
    assert suspect_outliers(s, 3.0).tolist() == [False, False, True, False, False]


def _long(rows):
    return pd.DataFrame(rows, columns=["date", "item", "type", "market", "price"]).assign(
        date=lambda d: pd.to_datetime(d["date"])
    )


def test_trading_days_ignore_dates_with_only_missing_prices():
    df = _long(
        [
            ("2020-01-01", "A", "Wholesale", "Dambulla", 10.0),
            ("2020-01-02", "A", "Wholesale", "Dambulla", np.nan),  # no price -> not a trading day
            ("2020-01-03", "A", "Wholesale", "Pettah", 10.0),  # other market -> not counted
        ]
    )
    assert list(trading_days(df, "Dambulla")) == [pd.Timestamp("2020-01-01")]


def test_coverage_counts_absent_rows_as_missing():
    df = _long(
        [
            ("2020-01-01", "A", "Wholesale", "Dambulla", 10.0),
            ("2020-01-02", "A", "Wholesale", "Dambulla", 11.0),
            ("2020-01-03", "A", "Wholesale", "Dambulla", 12.0),
            ("2020-01-01", "B", "Wholesale", "Dambulla", 5.0),  # B has no rows at all on 2nd/3rd
        ]
    )
    days = trading_days(df, "Dambulla")
    cov = coverage_table(df, days, date(2020, 1, 1)).set_index("item")["coverage"]
    assert cov["A"] == 1.0
    assert cov["B"] == pytest.approx(1 / 3)


def test_select_items_applies_threshold_and_cap():
    cfg = load_config()
    cov = pd.DataFrame(
        {
            "item": cfg.data.candidate_items + ["Potato (Imp)"],
            "market": cfg.data.market_target,
            "type": cfg.data.type_target,
            "coverage": np.linspace(0.99, 0.80, len(cfg.data.candidate_items) + 1),
        }
    )
    sel = select_items(cov, cfg)
    assert "Potato (Imp)" not in set(sel["item"])  # not a local candidate
    assert sel["selected"].sum() <= cfg.data.max_items
    assert (sel.loc[sel["selected"], "coverage"] >= cfg.data.min_coverage).all()
