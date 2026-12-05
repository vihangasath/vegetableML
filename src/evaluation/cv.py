"""Walk-forward (expanding-window) cross-validation with an embargo, on the Train block only.

    fold 1: train [start ............ v1)  | embargo | validate [v1 .. v1 + L)
    fold 2: train [start ..................... v2)  | embargo | validate [v2 .. v2 + L)
    ...

- Folds are defined by DATE, so every vegetable on a given day lands in the same fold
  (otherwise Tomato on 3 March could train a model validated on Beans on 3 March - same-day
  market shocks would leak across items).
- Embargo: a training row is kept only if its label date (t + h trading days) is before the
  validation window starts, so no training label "sees" validation prices.
- Expanding window: each fold trains on everything before it - mirrors how the model would be
  retrained over time. Never shuffle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import Config


@dataclass(frozen=True)
class Fold:
    k: int
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    train_idx: np.ndarray
    val_idx: np.ndarray


def label_dates(dates: pd.Series, horizon: int) -> pd.Series:
    """Map each row's date to the date h trading days later (NaT if beyond the data)."""
    days = pd.DatetimeIndex(sorted(dates.unique()))
    nxt = pd.Series(days, index=days).shift(-horizon)
    return dates.map(nxt)


def walk_forward_folds(df: pd.DataFrame, cfg: Config) -> list[Fold]:
    """Folds over the labelled Train rows of ``df`` (needs columns date, split)."""
    train = df[df["split"] == "train"]
    end = pd.Timestamp(cfg.splits.train_end)
    months = cfg.cv.fold_months
    lab_date = label_dates(df["date"], cfg.targets.horizon)
    folds = []
    for k in range(cfg.cv.n_folds):
        n_back = cfg.cv.n_folds - k
        v_start = (end + pd.Timedelta(days=1)) - pd.DateOffset(months=months * n_back)
        v_end = v_start + pd.DateOffset(months=months) - pd.Timedelta(days=1)
        tr = train.index[(lab_date[train.index] < v_start).to_numpy()]
        va = train.index[((train["date"] >= v_start) & (train["date"] <= v_end)).to_numpy()]
        folds.append(Fold(k + 1, v_start, v_end, tr.to_numpy(), va.to_numpy()))
    return folds


def describe_folds(folds: list[Fold], df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in folds:
        tr, va = df.loc[f.train_idx], df.loc[f.val_idx]
        rows.append(
            {
                "fold": f.k,
                "train_end": tr["date"].max().date(),
                "val_start": f.val_start.date(),
                "val_end": f.val_end.date(),
                "train_rows": len(tr),
                "val_rows": len(va),
                "val_spike_rate": round(float(va["y_spike"].mean()), 3),
            }
        )
    return pd.DataFrame(rows)
