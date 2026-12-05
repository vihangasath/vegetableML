"""A tiny common interface so CV, evaluation, API and UI treat every model the same way.

Every model takes the FULL features frame (features + metadata columns) and selects what it
needs itself. Classifiers return a risk *score* (a probability when ``probabilistic``);
regressors return a predicted ``y_ratio``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Model(ABC):
    name: str = "model"
    task: str = "clf"  # "clf" or "reg"
    probabilistic: bool = True

    @abstractmethod
    def fit(self, df: pd.DataFrame, y: pd.Series) -> Model: ...

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> np.ndarray: ...

    def params(self) -> dict:
        return {}


def labelled(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Rows usable for training/evaluating ``task`` (label known)."""
    col = "y_spike" if task == "clf" else "y_ratio"
    return df[df[col].notna()]


def target(df: pd.DataFrame, task: str) -> pd.Series:
    return df["y_spike"].astype(int) if task == "clf" else df["y_ratio"]


def balanced_weights(y: pd.Series) -> np.ndarray:
    """Inverse class-frequency weights (sum = n), fitted on the rows passed in (Train only)."""
    y = np.asarray(y, int)
    pos = y.mean()
    return np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))
