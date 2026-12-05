"""All evaluation metrics (docs/05). Pure functions: arrays/frames in, dict of floats out.

Classification is scored on a continuous ``score`` (probability, or any monotone risk score for
naive baselines) plus a binary ``pred`` at the frozen decision threshold. Probability-quality
metrics (Brier, log loss, ECE) are only meaningful when ``score`` is a probability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

# ------------------------------------------------------------------ classification


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Weighted mean |observed rate - mean predicted probability| over equal-width bins."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def classification_metrics(
    y: np.ndarray, score: np.ndarray, pred: np.ndarray, probabilistic: bool = True
) -> dict[str, float]:
    """Threshold-free + thresholded + (optionally) probability-quality metrics."""
    y, score, pred = np.asarray(y, int), np.asarray(score, float), np.asarray(pred, int)
    out = {
        "pr_auc": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score) if len(np.unique(y)) > 1 else np.nan,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "positive_rate": float(y.mean()),
        "alert_rate": float(pred.mean()),
    }
    if probabilistic:
        p = np.clip(score, 1e-6, 1 - 1e-6)
        out |= {
            "brier": brier_score_loss(y, p),
            "log_loss": log_loss(y, p, labels=[0, 1]),
            "ece": expected_calibration_error(y, p),
        }
    return {k: float(v) for k, v in out.items()}


def confusion(y: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(
        np.asarray(y, int), np.asarray(pred, int), labels=[0, 1]
    ).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def event_metrics(frame: pd.DataFrame, horizon: int) -> dict[str, float]:
    """Event-level recall, warning lead time and false alarms (docs/05).

    ``frame`` needs columns date, item, y_spike, pred (one row per labelled decision date).
    An *event* is a run of consecutive decision rows (per item) with y_spike = 1; it starts at
    decision row s, so the price itself first exceeds the threshold at trading row s + h.
    The event is *caught* if a warning (pred = 1) fires on any decision row in [s - h, s].
    Lead time = trading rows from the first such warning to the spike's first price day (s + h).
    """
    caught, leads, n_events = 0, [], 0
    for _, g in frame.sort_values("date").groupby("item"):
        y = g["y_spike"].to_numpy(int)
        w = g["pred"].to_numpy(int)
        starts = np.flatnonzero((y == 1) & (np.r_[0, y[:-1]] == 0))
        for s in starts:
            n_events += 1
            window = np.flatnonzero(w[max(0, s - horizon) : s + 1])
            if window.size:
                caught += 1
                first = max(0, s - horizon) + window[0]
                leads.append((s + horizon) - first)
    months = max(frame["date"].dt.to_period("M").nunique(), 1)
    fp = int(((frame["pred"] == 1) & (frame["y_spike"] == 0)).sum())
    n_items = max(frame["item"].nunique(), 1)
    return {
        "n_events": float(n_events),
        "event_recall": caught / n_events if n_events else np.nan,
        "median_lead_days": float(np.median(leads)) if leads else np.nan,
        "false_alarms_per_item_month": fp / (months * n_items),
    }


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """Threshold maximising F1 (searched over observed scores). Returns (threshold, f1)."""
    y, score = np.asarray(y, int), np.asarray(score, float)
    best_t, best_f = 0.5, -1.0
    for t in np.unique(np.quantile(score, np.linspace(0.01, 0.99, 197))):
        f = f1_score(y, score >= t, zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), float(f)
    return best_t, best_f


def precision_threshold(y: np.ndarray, score: np.ndarray, target: float) -> float:
    """Lowest threshold whose precision >= target (NaN if never reached)."""
    y, score = np.asarray(y, int), np.asarray(score, float)
    for t in np.unique(np.quantile(score, np.linspace(0.01, 0.99, 197))):
        pred = score >= t
        if pred.any() and precision_score(y, pred, zero_division=0) >= target:
            return float(t)
    return float("nan")


# ------------------------------------------------------------------ regression


def regression_metrics(
    y_ratio: np.ndarray,
    pred_ratio: np.ndarray,
    m_t: np.ndarray,
    p_t: np.ndarray,
    naive_ratio: np.ndarray,
) -> dict[str, float]:
    """Metrics in model space (log ratio) and user space (Rs./kg), plus MASE vs persistence."""
    y, yh = np.asarray(y_ratio, float), np.asarray(pred_ratio, float)
    m, p = np.asarray(m_t, float), np.asarray(p_t, float)
    price, price_hat = m * np.exp(y), m * np.exp(yh)
    naive_mae = mean_absolute_error(y, naive_ratio)
    mae = mean_absolute_error(y, yh)
    return {
        "mae_ratio": float(mae),
        "rmse_ratio": float(np.sqrt(mean_squared_error(y, yh))),
        "r2": float(r2_score(y, yh)),
        "mae_rs": float(mean_absolute_error(price, price_hat)),
        "rmse_rs": float(np.sqrt(mean_squared_error(price, price_hat))),
        "mape": float(np.mean(np.abs(price - price_hat) / price)),
        "smape": float(
            np.mean(2 * np.abs(price - price_hat) / (np.abs(price) + np.abs(price_hat)))
        ),
        "directional_accuracy": float(np.mean(np.sign(price - p) == np.sign(price_hat - p))),
        "mase": float(mae / naive_mae) if naive_mae > 0 else np.nan,
    }


# ------------------------------------------------------------------ intervals


def interval_metrics(
    y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float
) -> dict[str, float]:
    """Coverage, mean width and Winkler (interval) score for a (1 - alpha) interval."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    width = hi - lo
    below, above = y < lo, y > hi
    winkler = width + (2 / alpha) * ((lo - y) * below + (y - hi) * above)
    return {
        "coverage": float(np.mean(~below & ~above)),
        "mean_width": float(np.mean(width)),
        "winkler": float(np.mean(winkler)),
    }
