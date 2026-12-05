"""Explainable Boosting Machine (core model, tasks T6/T8).

EBM = GA2M: g(E[y]) = b0 + sum_j f_j(x_j) + sum_(i,j) f_ij(x_i, x_j), each f learned by cyclic
gradient boosting of tiny one-feature trees, bagged for stability (docs/04, docs/10).

The wrapper adds: feature selection (v2 pruning), optional monotone constraints, class-balancing
sample weights fitted on the training rows only, and save/load helpers.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor

from src.config import Config
from src.models.base import Model, balanced_weights

warnings.filterwarnings("ignore", message="Missing values detected", module="interpret")

EBM_PARAM_KEYS = (
    "interactions",
    "max_bins",
    "learning_rate",
    "max_rounds",
    "early_stopping_rounds",
    "min_samples_leaf",
    "outer_bags",
    "inner_bags",
)


def ebm_params(cfg: Config, **overrides) -> dict:
    """Base EBM hyperparameters from config, with overrides (e.g. a tuning-grid point)."""
    p = {k: getattr(cfg.ebm, k) for k in EBM_PARAM_KEYS}
    p.update(overrides)
    return p


class EBM(Model):
    def __init__(
        self,
        task: str,
        features: list[str],
        params: dict,
        seed: int,
        use_sample_weight: bool = True,
        monotone: dict[str, int] | None = None,
        name: str = "ebm",
    ):
        self.task, self.name = task, name
        self.features = list(features)
        self.hparams = dict(params)
        self.seed = seed
        self.use_sample_weight = use_sample_weight and task == "clf"
        self.monotone = dict(monotone or {})
        self.probabilistic = task == "clf"
        cls = ExplainableBoostingClassifier if task == "clf" else ExplainableBoostingRegressor
        mono = [self.monotone.get(f, 0) for f in self.features] if self.monotone else None
        self.model = cls(
            feature_names=self.features,
            random_state=seed,
            n_jobs=-1,
            monotone_constraints=mono,
            **self.hparams,
        )

    def fit(self, df: pd.DataFrame, y: pd.Series) -> EBM:
        w = balanced_weights(y) if self.use_sample_weight else None
        self.model.fit(df[self.features], np.asarray(y), sample_weight=w)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.features]
        if self.task == "clf":
            return self.model.predict_proba(X)[:, 1]
        return self.model.predict(X)

    def params(self) -> dict:
        return self.hparams | {
            "use_sample_weight": self.use_sample_weight,
            "n_features": len(self.features),
            "monotone": ",".join(f"{k}:{v}" for k, v in self.monotone.items()),
        }


def save(model: Model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: Path) -> Model:
    return joblib.load(path)
