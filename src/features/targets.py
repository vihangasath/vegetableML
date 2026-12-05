"""Targets and time splits (task T3). See docs/03 and docs/02.

For item i on trading day t, with horizon h and trailing window W:

    m_t     = median(p_{t-W+1} .. p_t)        trailing median INCLUDING today (past only)
    y_ratio = log(p_{t+h} / m_t)              regression target
    y_spike = 1 if p_{t+h} / m_t > threshold   classification target

Everything on the right of m_t is in the past; only the label looks forward. That asymmetry is
the whole point: features describe what we know at t, the label is what happens at t+h.

Splits are assigned by *date*, and the last h trading days of Train and of Calibration become
"embargo": their labels would look across the boundary into the next block.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config

SPLITS = ("train", "calib", "test")


def trailing_median(p: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Rolling median over the last ``window`` rows including the current one (past-only)."""
    return p.rolling(window, min_periods=min_periods).median()


def make_targets(
    clean: pd.DataFrame, horizon: int, window: int, min_periods: int, threshold: float
) -> pd.DataFrame:
    """Add ``m_t``, ``p_t``, ``p_future``, ``y_ratio``, ``y_spike`` per item.

    ``clean`` must be a complete (date x item) grid on trading days, so ``shift(-h)`` is exactly
    h trading days. ``m_t``/``p_t`` use the filled price (known at t); ``p_future`` uses the
    unfilled ``price_target`` so labels are never invented by forward-fill.
    """
    df = clean.sort_values(["item", "date"]).copy()
    g = df.groupby("item", sort=False)
    df["p_t"] = df["price_dmb_wh"]
    df["m_t"] = g["price_dmb_wh"].transform(lambda s: trailing_median(s, window, min_periods))
    df["p_future"] = g["price_target"].shift(-horizon)  # per item: never crosses into another item
    ratio = df["p_future"] / df["m_t"]
    df["y_ratio"] = np.log(ratio)
    # Keep NaN (not 0) where the label is unknown, so those rows can be dropped, not mislabelled.
    df["y_spike"] = (ratio > threshold).astype(float).where(ratio.notna())
    return df


def assign_splits(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """Label each row train / calib / test / embargo (or 'none' outside all blocks), by date.

    Embargo rule: a row at t is embargoed if t is in a block but t+h (its label date, counted in
    trading days) falls after that block's end. That is exactly the last h trading days.
    """
    s = cfg.splits
    blocks = {
        "train": (s.train_start, s.train_end),
        "calib": (s.calib_start, s.calib_end),
        "test": (s.test_start, s.test_end),
    }
    days = pd.DatetimeIndex(sorted(df["date"].unique()))
    label_day = pd.Series(days, index=days).shift(-cfg.targets.horizon)  # t -> t+h trading days

    split_by_day = pd.Series("none", index=days, dtype=object)
    for name, (start, end) in blocks.items():
        in_block = (days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))
        split_by_day[in_block] = name
        if name != "test":  # test labels may run past the data end; those rows get NaN labels
            crosses = in_block & (label_day > pd.Timestamp(end)).to_numpy()
            split_by_day[crosses] = "embargo"
    return df["date"].map(split_by_day).rename("split")


def spike_rate_table(df: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    """Share of labelled rows with p_future / m_t > threshold, per item and overall."""
    lab = df.dropna(subset=["y_ratio"])
    ratio = np.exp(lab["y_ratio"])
    out = pd.DataFrame({f"{t:.2f}": (ratio > t).groupby(lab["item"]).mean() for t in thresholds})
    out.loc["ALL"] = [(ratio > t).mean() for t in thresholds]
    out.insert(0, "n_rows", list(lab.groupby("item").size()) + [len(lab)])
    return out.rename_axis("item").reset_index()


def choose_threshold(
    overall_rates: dict[float, float], lo: float, hi: float, default: float
) -> float:
    """Keep ``default`` if its overall spike rate is within [lo, hi]; else the in-range threshold
    whose rate is closest to the middle of the range; else the closest one overall."""
    if lo <= overall_rates[default] <= hi:
        return default
    mid = (lo + hi) / 2
    in_range = {t: r for t, r in overall_rates.items() if lo <= r <= hi}
    pool = in_range or overall_rates
    return min(pool, key=lambda t: abs(pool[t] - mid))


def run(cfg: Config) -> pd.DataFrame:
    """Pipeline step: spike-rate table on TRAIN rows -> reports/tables/spike_rates.md."""
    clean = pd.read_parquet(cfg.path("data/interim/prices_clean.parquet"))
    t = cfg.targets
    df = make_targets(clean, t.horizon, t.baseline_window, t.min_periods, t.spike_threshold)
    df["split"] = assign_splits(df, cfg).to_numpy()

    train = df[df["split"] == "train"]  # choose the definition without looking at calib/test
    table = spike_rate_table(train, t.threshold_candidates)
    overall = {th: table.iloc[-1][f"{th:.2f}"] for th in t.threshold_candidates}
    lo, hi = t.spike_rate_range
    chosen = choose_threshold(overall, lo, hi, t.spike_threshold)

    labelled = df.dropna(subset=["y_spike"])
    per_split = labelled.groupby("split")["y_spike"].agg(rows="size", spike_rate="mean")
    lines = [
        "# Spike rate by threshold (Train block only)",
        "",
        f"Share of labelled Train rows where price in {t.horizon} trading days > threshold x "
        f"trailing {t.baseline_window}-day median. Target range: {lo:.0%}-{hi:.0%} overall.",
        "",
        table.to_markdown(index=False, floatfmt=".3f"),
        "",
        f"**Configured threshold:** {t.spike_threshold:.2f} -> overall rate "
        f"{overall[t.spike_threshold]:.1%}. **Rule-based choice:** {chosen:.2f}.",
        "",
        f"## Rows and spike rate per split (threshold {t.spike_threshold:.2f})",
        "",
        per_split.reset_index().to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    out = cfg.path("reports/tables/spike_rates.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"[targets] overall train spike rate at {t.spike_threshold}: "
        f"{overall[t.spike_threshold]:.1%}; rule picks {chosen} -> {out}"
    )
    return table
