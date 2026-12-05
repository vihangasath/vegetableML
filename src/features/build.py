"""Feature building (task T4): clean prices -> ``data/processed/features.parquet``.

Golden rule: a feature at decision date t may only use information available at or before t.
Every operation below is therefore one of:
- ``shift(k)`` with k >= 0 (look back k trading days),
- ``rolling(w)`` (window ending at t, inclusive),
- a same-day cross-section (other vegetables' prices on day t),
- the published calendar (known in advance).
``tests/test_features.py`` checks this by changing every price after t and asserting that no
feature at t moves.

Groups (docs/03): A own-price dynamics, B market structure, C cross-vegetable, D calendar,
E item identity, F weather (only if ``features.use_weather``; not built while gated off).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import Config
from src.features.calendar import calendar_features
from src.features.targets import assign_splits, make_targets


@dataclass(frozen=True)
class Feature:
    name: str
    group: str
    formula: str


def feature_registry(cfg: Config) -> list[Feature]:
    """Every model feature with its group and formula. Order = column order in the output."""
    f = cfg.features
    w = cfg.targets.baseline_window
    reg: list[Feature] = []
    for k in f.price_lags:
        reg.append(Feature(f"r_lag_{k}", "A", f"log(p_(t-{k}) / m_t)"))
    for k in f.return_windows:
        reg.append(Feature(f"ret_{k}", "A", f"log(p_t / p_(t-{k}))  (momentum)"))
    for k in f.vol_windows:
        reg.append(Feature(f"vol_{k}", "A", f"std of daily log returns over last {k} days"))
    reg += [
        Feature(f"z_{w}", "A", f"(p_t - mean_{w}) / std_{w} of price over last {w} days"),
        Feature(f"max_ratio_{w}", "A", f"max(p over last {w} days) / m_t"),
        Feature(f"min_ratio_{w}", "A", f"min(p over last {w} days) / m_t"),
        Feature(
            "days_since_last_spike",
            "A",
            "trading days since the last spike whose label resolved at or before t",
        ),
        Feature("is_imputed_recent", "A", "number of forward-filled prices in the last 5 days"),
        Feature("spread_pettah", "B", "log(Pettah wholesale_t / Dambulla wholesale_t)"),
        Feature("retail_margin", "B", "log(Dambulla retail_t / Dambulla wholesale_t)"),
        Feature("spread_pettah_chg5", "B", "spread_pettah_t - spread_pettah_(t-5)"),
        Feature("retail_margin_chg5", "B", "retail_margin_t - retail_margin_(t-5)"),
        Feature("basket_ratio", "C", "median over OTHER selected items of log(p_t / m_t)"),
        Feature(
            "upcountry_basket_ratio",
            "C",
            "same, over other up-country items only (market-wide hill-country supply shock)",
        ),
        Feature("dow", "D", "day of week (0 = Monday)"),
        Feature("month", "D", "calendar month"),
        Feature("week_of_year", "D", "ISO week number"),
        Feature("days_to_next_holiday", "D", "calendar days to next public/Poya holiday"),
        Feature("days_since_last_holiday", "D", "calendar days since last public/Poya holiday"),
        Feature("days_to_next_poya", "D", "calendar days to next Full Moon Poya day"),
        Feature(
            "is_festival_window",
            "D",
            "New Year (Apr 1-20), Christmas-New Year (Dec 15-Jan 5), Vesak/Deepavali +/-3d",
        ),
        Feature("season", "D", "Maha (Oct-Mar) / Yala (Apr-Sep)"),
        Feature("monsoon_period", "D", "NEM / FIM / SWM / SIM"),
        Feature("item", "E", "vegetable name (categorical)"),
    ]
    if f.use_weather:
        raise NotImplementedError("weather features (group F) are gated until lecturer approval")
    return reg


def feature_columns(cfg: Config) -> list[str]:
    """Names of the model input columns, in order."""
    return [f.name for f in feature_registry(cfg)]


# ---------------------------------------------------------------- group A + B (per item)


def _days_since_last(flag: pd.Series) -> pd.Series:
    """Rows since the last True in ``flag`` (0 on a True row); NaN before the first True."""
    pos = pd.Series(np.arange(len(flag)), index=flag.index, dtype=float)
    last = pos.where(flag.fillna(False).astype(bool)).ffill()
    return pos - last


def per_item_features(g: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Groups A and B for ONE item (rows sorted by date on the trading-day grid)."""
    f, t = cfg.features, cfg.targets
    w = t.baseline_window
    minp = lambda n: max(2, math.ceil(f.rolling_min_frac * n))  # noqa: E731
    p, m = g["price_dmb_wh"], g["m_t"]
    logp = np.log(p)
    dret = logp.diff()
    out = {}
    for k in f.price_lags:
        out[f"r_lag_{k}"] = np.log(p.shift(k) / m)
    for k in f.return_windows:
        out[f"ret_{k}"] = logp - logp.shift(k)
    for k in f.vol_windows:
        out[f"vol_{k}"] = dret.rolling(k, min_periods=minp(k)).std()
    roll = p.rolling(w, min_periods=minp(w))
    out[f"z_{w}"] = (p - roll.mean()) / roll.std()
    out[f"max_ratio_{w}"] = roll.max() / m
    out[f"min_ratio_{w}"] = roll.min() / m
    # The label of day t-h ("was there a spike?") only becomes known at t (it needs p_t).
    # Shifting labels forward by h makes each row see only labels that have already resolved.
    spike_known = g["y_spike"].shift(t.horizon) == 1
    out["days_since_last_spike"] = _days_since_last(spike_known)
    out["is_imputed_recent"] = g["is_imputed"].rolling(5, min_periods=1).sum()

    out["spread_pettah"] = np.log(g["price_pet_wh"] / p)
    out["retail_margin"] = np.log(g["price_dmb_rt"] / p)
    out["spread_pettah_chg5"] = out["spread_pettah"] - out["spread_pettah"].shift(5)
    out["retail_margin_chg5"] = out["retail_margin"] - out["retail_margin"].shift(5)
    return pd.DataFrame(out, index=g.index)


# ---------------------------------------------------------------- group C (cross-section)


def basket_features(df: pd.DataFrame, upcountry: list[str]) -> pd.DataFrame:
    """Median log(p/m) of the OTHER items on the same day (all items / up-country items).

    Excluding the item itself avoids just copying its own r_lag_0 into the basket signal.
    """
    r0 = df.pivot(index="date", columns="item", values="r_lag_0")
    items = list(r0.columns)
    ups = [i for i in items if i in upcountry]
    parts = []
    for item in items:
        others = [i for i in items if i != item]
        up_others = [i for i in ups if i != item]
        parts.append(
            pd.DataFrame(
                {
                    "date": r0.index,
                    "item": item,
                    "basket_ratio": r0[others].median(axis=1, skipna=True).to_numpy(),
                    "upcountry_basket_ratio": (
                        r0[up_others].median(axis=1, skipna=True).to_numpy()
                        if up_others
                        else np.nan
                    ),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- assemble


def build_features(clean: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """clean (date x item grid) -> targets + all features + split, one row per (date, item)."""
    t = cfg.targets
    df = make_targets(clean, t.horizon, t.baseline_window, t.min_periods, t.spike_threshold)
    df = df.sort_values(["item", "date"]).reset_index(drop=True)
    ab = pd.concat([per_item_features(g, cfg) for _, g in df.groupby("item", sort=False)]).loc[
        df.index
    ]
    df = pd.concat([df, ab], axis=1)
    df = df.merge(basket_features(df, cfg.features.upcountry_items), on=["date", "item"])
    df = df.merge(calendar_features(pd.DatetimeIndex(df["date"].unique()), cfg), on="date")
    df["split"] = assign_splits(df, cfg).to_numpy()

    meta = [
        "date",
        "item",
        "split",
        "y_ratio",
        "y_spike",
        "m_t",
        "p_t",
        "p_future",
        "is_imputed",
        "post_ditwah",
    ]
    feats = [c for c in feature_columns(cfg) if c not in meta]
    return df[meta + feats].sort_values(["date", "item"]).reset_index(drop=True)


def write_dictionary(df: pd.DataFrame, cfg: Config) -> str:
    """Markdown feature dictionary with formula, group and missing share per feature."""
    groups = {
        "A": "Own-price dynamics",
        "B": "Market structure",
        "C": "Cross-vegetable",
        "D": "Calendar",
        "E": "Item identity",
        "F": "Weather",
    }
    lab = df[df["y_ratio"].notna()]
    lines = [
        "# Feature dictionary",
        "",
        "Generated by `make features` (src/features/build.py). Notation: p = Dambulla wholesale "
        f"price (Rs./kg), m_t = trailing {cfg.targets.baseline_window}-trading-day median "
        "including t. All features use information available at or before t.",
        "",
        f"Weather features (group F): {'ON' if cfg.features.use_weather else 'OFF (gated)'}.",
        "",
        "| feature | group | formula | missing (labelled rows) |",
        "|---|---|---|---|",
    ]
    for f in feature_registry(cfg):
        miss = lab[f.name].isna().mean()
        lines.append(f"| `{f.name}` | {f.group} - {groups[f.group]} | {f.formula} | {miss:.1%} |")
    lines += [
        "",
        "## Targets and metadata",
        "",
        "| column | meaning |",
        "|---|---|",
        f"| `y_ratio` | log(p_(t+{cfg.targets.horizon}) / m_t), regression target |",
        f"| `y_spike` | 1 if p_(t+{cfg.targets.horizon}) / m_t > {cfg.targets.spike_threshold}, "
        "classification target |",
        "| `p_future` | un-imputed price h trading days ahead (label source, never a feature) |",
        "| `split` | train / calib / test / embargo |",
        "| `post_ditwah` | 1 inside the Cyclone Ditwah window - for stress-test slicing only |",
        "",
    ]
    return "\n".join(lines)


def run(cfg: Config) -> pd.DataFrame:
    """Pipeline step: prices_clean.parquet -> processed/features.parquet + feature_dictionary.md."""
    clean = pd.read_parquet(cfg.path("data/interim/prices_clean.parquet"))
    df = build_features(clean, cfg)
    out = cfg.path("data/processed/features.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    cfg.path("reports/feature_dictionary.md").write_text(write_dictionary(df, cfg), "utf-8")
    labelled = df["y_ratio"].notna().sum()
    print(
        f"[features] {len(df):,} rows ({labelled:,} labelled), "
        f"{len(feature_columns(cfg))} features -> {out}"
    )
    return df
