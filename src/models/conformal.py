"""Conformal prediction intervals for the EBM regressor (task T7, docs/04).

Split conformal (static):
  1. residuals r_i = |y_i - yhat_i| on the Calibration block (data the model never trained on)
  2. q = the ceil((n+1)(1-alpha))/n empirical quantile of r
  3. interval = yhat +/- q          -> coverage >= 1 - alpha if data are exchangeable

Adaptive conformal inference (ACI, Gibbs & Candes 2021) for drifting time series:
  alpha_(t+1) = alpha_t + gamma * (alpha - err_t)      err_t = 1 if y_t fell outside
  Misses shrink alpha_t (wider intervals), hits grow it back. Labels arrive h trading days
  late, so the update at date t only uses errors of rows whose label date is <= t.

MAPIE's ``SplitConformalRegressor`` is run as a cross-check of the manual implementation, so
our numbers never depend on a moving third-party API.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import Config
from src.evaluation.metrics import interval_metrics
from src.models.base import Model


def conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """k-th smallest |residual| with k = ceil((n + 1)(1 - alpha)) - the finite-sample-valid
    split-conformal quantile. If k > n (tiny calibration set) the interval is unbounded."""
    r = np.sort(np.abs(np.asarray(residuals, float)))
    n = len(r)
    if alpha <= 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float("inf")
    return float(r[max(k, 1) - 1])


def fit_split_conformal(model: Model, calib: pd.DataFrame, alphas: list[float]) -> dict:
    resid = np.abs(calib["y_ratio"].to_numpy() - model.predict(calib))
    return {
        "alphas": list(alphas),
        "q": {a: conformal_quantile(resid, a) for a in alphas},
        "residuals": resid,
        "n_calib": len(resid),
    }


def intervals(conf: dict, pred: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    q = conf["q"][alpha]
    return pred - q, pred + q


def mapie_quantiles(model: Model, calib: pd.DataFrame, alphas: list[float]) -> dict:
    """Same intervals via MAPIE 1.x (prefit estimator) -> half-widths, for cross-checking."""
    from mapie.regression import SplitConformalRegressor

    X = calib[model.features]
    scr = SplitConformalRegressor(
        model.model, confidence_level=[1 - a for a in alphas], prefit=True
    )
    scr.conformalize(X, calib["y_ratio"].to_numpy())
    _, iv = scr.predict_interval(X.head(1))
    return {a: float((iv[0, 1, i] - iv[0, 0, i]) / 2) for i, a in enumerate(alphas)}


def holdout_coverage(model: Model, calib: pd.DataFrame, alpha: float) -> float:
    """Gate check: conformalize on the first half of Calibration, measure coverage on the second."""
    c = calib.sort_values("date")
    cut = c["date"].iloc[len(c) // 2]
    first, second = c[c["date"] < cut], c[c["date"] >= cut]
    conf = fit_split_conformal(model, first, [alpha])
    lo, hi = intervals(conf, model.predict(second), alpha)
    return interval_metrics(second["y_ratio"], lo, hi, alpha)["coverage"]


def summary(conf: dict, model: Model, calib: pd.DataFrame, cfg: Config) -> dict:
    out = {"n_calib": conf["n_calib"], "q": {str(a): q for a, q in conf["q"].items()}}
    try:
        out["mapie_q"] = {
            str(a): q for a, q in mapie_quantiles(model, calib, conf["alphas"]).items()
        }
    except Exception as exc:  # pragma: no cover - API drift must not break the pipeline
        out["mapie_error"] = repr(exc)
    out["holdout_coverage"] = {str(a): holdout_coverage(model, calib, a) for a in conf["alphas"]}
    return out


def adaptive_intervals(
    frame: pd.DataFrame, pred: np.ndarray, conf: dict, alpha: float, gamma: float, horizon: int
) -> pd.DataFrame:
    """ACI over a chronologically ordered evaluation frame (columns date, y_ratio).

    Calibration residuals form the fixed score distribution; alpha_t adapts online with
    delayed feedback (a row's miss is only known h trading days after its date).
    """
    f = frame[["date", "y_ratio"]].copy()
    f["pred"] = pred
    f = f.sort_values("date", kind="stable")
    days = pd.DatetimeIndex(sorted(f["date"].unique()))
    resolve = dict(zip(days, pd.Series(days).shift(-horizon), strict=True))
    resid = conf["residuals"]
    cap = float(np.max(np.abs(resid))) * 2  # finite stand-in when alpha_t <= 0 (unbounded)

    def q_of(a: float) -> float:
        q = conformal_quantile(resid, min(a, 1.0))
        return cap if not np.isfinite(q) else q

    alpha_t, pending, rows = alpha, [], []
    for d, g in f.groupby("date", sort=True):
        # feedback: rows whose label resolved on or before d
        ready = [p for p in pending if p[0] <= d]
        pending = [p for p in pending if p[0] > d]
        for _, err in ready:
            alpha_t = alpha_t + gamma * (alpha - err)
        q = q_of(alpha_t)
        lo, hi = g["pred"] - q, g["pred"] + q
        err = ((g["y_ratio"] < lo) | (g["y_ratio"] > hi)).astype(int)
        for e in err:
            r = resolve.get(d)
            pending.append((r if pd.notna(r) else pd.Timestamp.max, e))
        rows.append(pd.DataFrame({"lo": lo, "hi": hi, "alpha_t": alpha_t}, index=g.index))
    return pd.concat(rows).reindex(frame.index)


def save(conf: dict, path: Path) -> None:
    joblib.dump(conf, path)


def load(path: Path) -> dict:
    return joblib.load(path)
