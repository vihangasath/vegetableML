"""Baselines (task T5): naive rules + lecture-covered models (comparison only, never core).

Preprocessing for the sklearn models lives INSIDE a ``Pipeline``, so imputation medians,
standardisation means/stds and one-hot categories are learned from the training rows passed to
``fit`` only (fold-train in CV, Train block in the final fit) - never from validation/test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

from src.config import Config
from src.models.base import Model

CATEGORICAL = ["item", "season", "monsoon_period"]


def preprocessor(features: list[str]) -> ColumnTransformer:
    """Median-impute + missing indicators + standardise numerics; one-hot categoricals."""
    cat = [c for c in features if c in CATEGORICAL]
    num = [c for c in features if c not in CATEGORICAL]
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    return ColumnTransformer(
        [
            ("num", numeric, num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ]
    )


class SklearnModel(Model):
    def __init__(
        self,
        name: str,
        task: str,
        estimator,
        features: list[str],
        probabilistic: bool = True,
        params: dict | None = None,
    ):
        self.name, self.task, self.probabilistic = name, task, probabilistic
        self.features = features
        self.pipe = Pipeline([("prep", preprocessor(features)), ("est", estimator)])
        self._params = params or {}

    def fit(self, df: pd.DataFrame, y: pd.Series) -> SklearnModel:
        self.pipe.fit(df[self.features], y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.task == "clf":
            return self.pipe.predict_proba(df[self.features])[:, 1]
        return self.pipe.predict(df[self.features])

    def params(self) -> dict:
        return self._params


class Persistence(Model):
    """'Next week looks like today': ratio forecast = log(p_t / m_t); risk score = same."""

    probabilistic = False

    def __init__(self, task: str):
        self.task, self.name = task, "naive_persistence"

    def fit(self, df, y):
        return self

    def predict(self, df):
        return df["r_lag_0"].fillna(0).to_numpy()


class SeasonalNaive(Model):
    """Ratio from the same item ~52 weeks earlier (its already-resolved label)."""

    probabilistic = False

    def __init__(self, task: str):
        self.task, self.name = task, "seasonal_naive"

    def fit(self, df, y):
        return self

    def predict(self, df):
        return df["sn_ratio"].fillna(0).to_numpy()


def add_seasonal_naive(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``sn_ratio``: y_ratio of the same item on the last trading day <= t - 364 days.

    That label resolved ~51 weeks before t, so it is past information (no leakage).
    """
    out = []
    for _, g in df.sort_values("date").groupby("item", sort=False):
        lookup = (
            g[["date", "y_ratio"]].dropna().rename(columns={"date": "src", "y_ratio": "sn_ratio"})
        )
        key = g[["date"]].assign(src=g["date"] - pd.Timedelta(days=364))
        merged = pd.merge_asof(
            key.sort_values("src"),
            lookup.sort_values("src"),
            on="src",
            direction="backward",
            tolerance=pd.Timedelta(days=10),
        )
        out.append(merged.set_index(key.sort_values("src").index)["sn_ratio"])
    return df.assign(sn_ratio=pd.concat(out).reindex(df.index))


def naive_threshold_score(cfg: Config) -> float:
    """Naive rules warn when today's ratio already exceeds the spike threshold."""
    return float(np.log(cfg.targets.spike_threshold))


def baseline_grid(cfg: Config, features: list[str]) -> list[Model]:
    """Every baseline x hyperparameter combo from ``config.baselines`` (small grids)."""
    b, seed = cfg.baselines, cfg.seed
    models: list[Model] = [
        Persistence("clf"),
        SeasonalNaive("clf"),
        Persistence("reg"),
        SeasonalNaive("reg"),
    ]
    for c in b.logistic_C:
        models.append(
            SklearnModel(
                "logistic",
                "clf",
                LogisticRegression(C=c, class_weight="balanced", max_iter=2000),
                features,
                params={"C": c},
            )
        )
    for c in b.svm_C:
        models.append(
            SklearnModel(
                "svm_rbf",
                "clf",
                SVC(
                    kernel="rbf",
                    C=c,
                    gamma="scale",
                    class_weight="balanced",
                    probability=True,
                    random_state=seed,
                ),
                features,
                params={"C": c},
            )
        )
        models.append(
            SklearnModel(
                "svr_rbf",
                "reg",
                SVR(kernel="rbf", C=c, gamma="scale", epsilon=b.svr_epsilon),
                features,
                params={"C": c},
            )
        )
    for d in b.rf_max_depth:
        models.append(
            SklearnModel(
                "random_forest",
                "clf",
                RandomForestClassifier(
                    n_estimators=b.rf_n_estimators,
                    max_depth=d,
                    min_samples_leaf=b.rf_min_samples_leaf,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=seed,
                ),
                features,
                params={"max_depth": d},
            )
        )
        models.append(
            SklearnModel(
                "random_forest",
                "reg",
                RandomForestRegressor(
                    n_estimators=b.rf_n_estimators,
                    max_depth=d,
                    min_samples_leaf=b.rf_min_samples_leaf,
                    n_jobs=-1,
                    random_state=seed,
                ),
                features,
                params={"max_depth": d},
            )
        )
    models.append(SklearnModel("linear", "reg", LinearRegression(), features))
    for a in b.ridge_alpha:
        models.append(SklearnModel("ridge", "reg", Ridge(alpha=a), features, params={"alpha": a}))
    return models
