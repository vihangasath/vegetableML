"""Cleaning (task T3): long raw prices -> one row per (trading day, item).

Steps, in this order:
1. **Trading-day grid.** One row for every Dambulla trading day x selected item, even where a
   price is missing. A complete grid is what makes ``shift(-h)`` mean "h trading days ahead"
   later; if missing days were simply absent rows, a shift would silently jump further.
2. **Outlier fix.** One-day data-entry errors (> factor x both neighbours, or < 1/factor) are set
   to NA and logged to ``reports/outliers_fixed.csv``. Real spikes persist, so they survive.
3. **Short-gap forward-fill.** Gaps of at most ``max_ffill_days`` trading days are filled with
   the last observed price and flagged ``is_imputed``. Longer gaps stay NA (EBM handles NA).

Outputs per series: ``price_dmb_wh`` (Dambulla wholesale, filled -> used for FEATURES) and
``price_target`` (Dambulla wholesale, outlier-fixed but NOT filled -> used for LABELS), plus
``price_pet_wh`` and ``price_dmb_rt`` (feature sources).

Note on look-ahead in step 2: deciding that day t is a typo uses the price on day t+1. In live
use that correction would arrive one day late. It affects a handful of rows (see the log) and
is standard data-entry cleaning; it is documented in DECISIONS.md and the model card.
"""

from __future__ import annotations

import pandas as pd

from src.config import Config
from src.data.profile import suspect_outliers, trading_days

# (market, type) -> column name in the clean table
SERIES = {
    ("Dambulla", "Wholesale"): "price_dmb_wh",
    ("Pettah", "Wholesale"): "price_pet_wh",
    ("Dambulla", "Retail"): "price_dmb_rt",
}


def to_grid(df: pd.DataFrame, days: pd.DatetimeIndex, items: list[str]) -> pd.DataFrame:
    """Reshape long prices to a complete (date x item) grid with one column per series."""
    df = df[df["item"].isin(items)]
    cols = {}
    for (market, typ), name in SERIES.items():
        s = df[(df["market"] == market) & (df["type"] == typ)]
        cols[name] = s.set_index(["date", "item"])["price"]
    wide = pd.DataFrame(cols)
    full = pd.MultiIndex.from_product([days, items], names=["date", "item"])
    return wide.reindex(full).sort_index(level=["item", "date"])


def fix_outliers(grid: pd.DataFrame, factor: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set one-day data-entry errors to NA in every series; return (grid, log of fixes)."""
    grid = grid.copy()
    log = []
    for col in SERIES.values():
        for item, s in grid[col].groupby(level="item"):
            mask = suspect_outliers(s, factor)
            if mask.any():
                observed = s.dropna()
                for idx in mask[mask].index:
                    pos = observed.index.get_loc(idx)
                    log.append(
                        {
                            "date": idx[0].date(),
                            "item": item,
                            "series": col,
                            "prev": observed.iloc[pos - 1],
                            "value": s[idx],
                            "next": observed.iloc[pos + 1],
                        }
                    )
                grid.loc[mask[mask].index, col] = float("nan")
    return grid, pd.DataFrame(log, columns=["date", "item", "series", "prev", "value", "next"])


def ffill_short_gaps(s: pd.Series, max_days: int) -> tuple[pd.Series, pd.Series]:
    """Forward-fill gaps of at most ``max_days`` consecutive NAs; longer gaps stay fully NA.

    (Plain ``ffill(limit=2)`` would fill the first 2 days of a 40-day gap too - inventing
    prices at the start of a long market closure. We only fill gaps that are short in total.)
    Leading NAs (before the first observation) are never filled. Returns (filled, is_imputed).
    """
    na = s.isna()
    run_id = (~na).cumsum()  # each NA run shares the id of the observation before it
    run_len = na.groupby(run_id).transform("sum")
    fillable = na & (run_len <= max_days) & (run_id > 0)
    filled = s.where(~fillable, s.ffill())
    return filled, fillable.astype(int)


def clean(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full cleaning: grid -> outlier fix -> short-gap ffill. Returns (clean table, outlier log)."""
    days = trading_days(df, cfg.data.market_target)
    grid = to_grid(df, days, cfg.data.items)
    grid, log = fix_outliers(grid, cfg.data.outlier_factor)

    # Labels must come from real observations only -> keep an unfilled copy.
    grid["price_target"] = grid["price_dmb_wh"]
    for col in SERIES.values():
        parts = [ffill_short_gaps(s, cfg.data.max_ffill_days) for _, s in grid[col].groupby("item")]
        grid[col] = pd.concat([p[0] for p in parts])
        if col == "price_dmb_wh":
            grid["is_imputed"] = pd.concat([p[1] for p in parts])
    return grid.reset_index(), log


def run(cfg: Config) -> pd.DataFrame:
    """Pipeline step: interim/prices_long.parquet -> interim/prices_clean.parquet + outlier log."""
    df = pd.read_parquet(cfg.path("data/interim/prices_long.parquet"))
    out, log = clean(df, cfg)
    out.to_parquet(cfg.path("data/interim/prices_clean.parquet"), index=False)
    log.to_csv(cfg.path("reports/outliers_fixed.csv"), index=False)
    n_imp = int(out["is_imputed"].sum())
    print(
        f"[clean] {len(out):,} rows ({out['item'].nunique()} items), "
        f"{len(log)} outliers fixed, {n_imp} target-price days imputed"
    )
    return out
