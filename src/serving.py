"""Shared inference layer for the API (FastAPI) and the web dashboard.

Loads the frozen artifacts once: EBM classifier + regressor, conformal quantiles, metadata, and
``models/serving_features.parquet`` (the feature rows for every (item, trading day), so the app
never recomputes features or calls any external service at runtime).
"""

from __future__ import annotations

import json
import os
from datetime import date
from functools import cached_property

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.explain.ebm_explain import explain_row, plain_language, what_if
from src.models import conformal
from src.models.ebm import load


class PredictionError(ValueError):
    """Raised for requests the model cannot answer (unknown item, no history, ...)."""


class Predictor:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.meta = json.loads(self.cfg.path("models/metadata.json").read_text())
        self.clf = load(self.cfg.path("models/ebm_clf.pkl"))
        self.reg = load(self.cfg.path("models/ebm_reg.pkl"))
        self.conf = conformal.load(self.cfg.path("models/conformal.pkl"))
        self.features = pd.read_parquet(self.cfg.path("models/serving_features.parquet"))
        self.threshold = float(self.meta["models"]["ebm_clf"]["threshold"])

    # ------------------------------------------------------------------ lookup

    @cached_property
    def items(self) -> list[str]:
        return sorted(self.features["item"].unique())

    def dates(self, item: str) -> list[date]:
        d = self.features.loc[
            (self.features["item"] == item) & self.features["m_t"].notna(), "date"
        ]
        return [x.date() for x in sorted(d)]

    def row(self, item: str, when: date | str) -> pd.DataFrame:
        if item not in self.items:
            raise PredictionError(f"unknown item '{item}'. Supported: {', '.join(self.items)}")
        ts = pd.Timestamp(when)
        r = self.features[(self.features["item"] == item) & (self.features["date"] == ts)]
        if r.empty:
            raise PredictionError(f"{ts.date()} is not a Dambulla trading day in the data")
        if pd.isna(r["m_t"].iloc[0]) or pd.isna(r["p_t"].iloc[0]):
            raise PredictionError(
                f"not enough price history for {item} on {ts.date()} "
                f"(needs {self.cfg.targets.min_periods} prior trading days with prices)"
            )
        return r

    # ------------------------------------------------------------------ predictions

    def risk_band(self, p: float) -> str:
        b = self.cfg.ui.risk_bands
        return "Low" if p < b.low else ("High" if p >= b.high else "Medium")

    def predict(self, item: str, when: date | str) -> dict:
        r = self.row(item, when)
        m_t, p_t = float(r["m_t"].iloc[0]), float(r["p_t"].iloc[0])
        prob = float(self.clf.predict(r)[0])
        ratio = float(self.reg.predict(r)[0])
        out = {
            "item": item,
            "date": str(pd.Timestamp(when).date()),
            "price_today": p_t,
            "median_ref": m_t,
            "spike_line": m_t * self.cfg.targets.spike_threshold,
            "spike_probability": prob,
            "spike_flag": bool(prob >= self.threshold),
            "risk_band": self.risk_band(prob),
            "threshold": self.threshold,
            "price_forecast": m_t * float(np.exp(ratio)),
        }
        for a in self.cfg.conformal.alphas:
            lo, hi = conformal.intervals(self.conf, np.array([ratio]), a)
            out[f"interval_{int(round((1 - a) * 100))}"] = [
                m_t * float(np.exp(lo[0])),
                m_t * float(np.exp(hi[0])),
            ]
        actual = r["p_future"].iloc[0]
        out["actual_future_price"] = None if pd.isna(actual) else float(actual)
        return out

    def explain(self, item: str, when: date | str, target: str = "spike") -> dict:
        r = self.row(item, when)
        model = self.clf if target == "spike" else self.reg
        e = explain_row(model, r)
        e["target"] = target
        e["reasons"] = plain_language(e)
        return e

    def whatif(self, item: str, when: date | str, overrides: dict, target: str = "spike") -> dict:
        r = self.row(item, when)
        model = self.clf if target == "spike" else self.reg
        unknown = set(overrides) - set(model.features)
        if unknown:
            raise PredictionError(f"unknown feature(s): {', '.join(sorted(unknown))}")
        return what_if(model, r, overrides)

    def history(self, item: str, end: date | str, n: int = 60) -> pd.DataFrame:
        f = self.features[
            (self.features["item"] == item) & (self.features["date"] <= pd.Timestamp(end))
        ]
        return f.sort_values("date").tail(n)[["date", "p_t", "m_t"]]

    def metrics(self) -> dict:
        p = self.cfg.path("reports/metrics.json")
        return json.loads(p.read_text()) if p.exists() else {}

    def health(self) -> dict:
        return {
            "status": "ok",
            "model_version": self.meta.get("model_version"),
            "data_sha256": self.meta.get("data_sha256"),
            "git_commit": self.meta.get("git_commit"),
            # commit of the code that is actually running (Render sets RENDER_GIT_COMMIT)
            "deploy_commit": os.getenv("RENDER_GIT_COMMIT") or os.getenv("DEPLOY_COMMIT"),
            "train_period": self.meta.get("train_period"),
            "test_period": self.meta.get("test_period"),
        }
