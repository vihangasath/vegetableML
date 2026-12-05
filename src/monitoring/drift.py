"""Monitoring (task T12, docs/07 sections 6-7): data drift + retraining-policy simulation.

1. Evidently data-drift report: reference = Train features, current = Test features
   -> reports/drift.html + reports/drift_summary.json (share of drifted features).
2. Retraining policy, demonstrated on the historical Test period in monthly batches. A retrain
   would be triggered when ANY of:
     - the month's drift score > the drift_quantile of Train months' scores (empirical null)
     - rolling 60-day 80% coverage < target - coverage_drop
     - rolling 60-day EBM PR-AUC < naive persistence PR-AUC - pr_auc_margin
   There is no new data in this project, so the policy is *simulated*, not live.

Why an empirical null: with autocorrelated daily prices, ANY single month looks "drifted" to
per-feature distance tests (in-sample Train months score 91-100% drifted features). So the drift
score of a month is compared with the scores of Train months, each measured against Train with
that month left out - i.e. "is this month more unusual than months usually are?".
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import Config


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, html_path) -> dict:
    """Run Evidently's DataDriftPreset; return overall share + per-column drift decisions.

    Evidently picks a test per column (e.g. normed Wasserstein distance for large numeric samples,
    K-S / chi-square p-values for small ones). A *distance* signals drift when >= threshold; a
    *p-value* signals drift when < threshold - so each column is judged by its own rule.
    """
    from evidently import Report
    from evidently.presets import DataDriftPreset

    snap = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    if html_path is not None:
        snap.save_html(str(html_path))
    summary: dict = {"drift_share": np.nan, "n_drifted": np.nan, "columns": {}}
    for m in snap.dict()["metrics"]:
        conf, val = m["config"], m["value"]
        if conf["type"].endswith("DriftedColumnsCount"):
            summary["drift_share"] = float(val["share"])
            summary["n_drifted"] = int(val["count"])
        elif conf["type"].endswith("ValueDrift"):
            method, thr = conf["method"], float(conf["threshold"])
            is_p = "p_value" in method.lower()
            summary["columns"][conf["column"]] = {
                "method": method,
                "score": float(val),
                "threshold": thr,
                "drifted": bool(val < thr) if is_p else bool(val >= thr),
            }
    summary["n_columns"] = reference.shape[1]
    return summary


def monitored_features(cfg: Config, feats: list[str]) -> list[str]:
    """Data-driven features (groups A-C). Calendar (D) shifts by design within any month, and
    the item mix (E) is fixed, so neither should trigger retraining."""
    from src.features.build import feature_registry

    groups = {f.name: f.group for f in feature_registry(cfg)}
    return [f for f in feats if groups.get(f) in {"A", "B", "C"}]


def monitored_share(summary: dict, monitored: list[str]) -> float:
    flags = [summary["columns"][c]["drifted"] for c in monitored if c in summary["columns"]]
    return float(np.mean(flags)) if flags else float("nan")


def drift_score(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str]) -> float:
    """Mean normalised Wasserstein distance (distance / reference std) over ``cols``."""
    from scipy.stats import wasserstein_distance

    vals = []
    for c in cols:
        r, k = ref[c].dropna().to_numpy(float), cur[c].dropna().to_numpy(float)
        sd = r.std()
        if len(r) > 1 and len(k) > 1 and sd > 0:
            vals.append(wasserstein_distance(r, k) / sd)
    return float(np.mean(vals)) if vals else float("nan")


def null_drift_scores(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Drift score of every Train month vs Train with that month left out."""
    train = df[df["split"] == "train"]
    month = train["date"].dt.to_period("M")
    out = {}
    for m in month.unique():
        cur = train[month == m]
        if len(cur) >= 20:
            out[str(m)] = drift_score(train[month != m], cur, cols)
    return pd.Series(out, name="drift_score")


def simulate_policy(
    cfg: Config, feats: list[str], df: pd.DataFrame, pred: pd.DataFrame
) -> tuple[pd.DataFrame, float]:
    """Month-by-month over Test: would the retraining policy have fired? Returns (table, limit)."""
    p = cfg.monitoring
    mon = monitored_features(cfg, feats)
    null = null_drift_scores(df, mon)
    limit = float(null.quantile(p.drift_quantile))
    ref = df[df["split"] == "train"]
    rows = []
    for month, g in pred.groupby(pred["date"].dt.to_period("M")):
        cur = df[(df["split"] == "test") & (df["date"].dt.to_period("M") == month)]
        if len(cur) < 20:
            continue
        d = drift_score(ref, cur, mon)
        end = g["date"].max()
        w = pred[(pred["date"] > end - pd.Timedelta(days=60)) & (pred["date"] <= end)]
        w = w[w["y_spike"].notna()]
        cov = float(np.mean((w["p_future"] >= w["lo_80"]) & (w["p_future"] <= w["hi_80"])))
        has_pos = w["y_spike"].sum() > 0
        ebm_ap = (
            average_precision_score(w["y_spike"], w["spike_probability"]) if has_pos else np.nan
        )
        naive_ap = (
            average_precision_score(w["y_spike"], np.log(w["p_t"] / w["m_t"]))
            if has_pos
            else np.nan
        )
        reasons = []
        if d > limit:
            reasons.append("drift")
        if cov < 0.8 - p.coverage_drop:
            reasons.append("coverage")
        if has_pos and ebm_ap < naive_ap - p.pr_auc_margin:
            reasons.append("below_naive")
        rows.append(
            {
                "month": str(month),
                "drift_score": round(d, 3),
                "drift_limit": round(limit, 3),
                "coverage80_60d": round(cov, 3),
                "ebm_pr_auc_60d": round(ebm_ap, 3),
                "naive_pr_auc_60d": round(naive_ap, 3),
                "retrain": bool(reasons),
                "reasons": ",".join(reasons),
            }
        )
    return pd.DataFrame(rows), limit


def run(cfg: Config) -> dict:
    from src.models.train import load_frame, model_features

    df = load_frame(cfg)
    feats = model_features(cfg)
    ref = df.loc[df["split"] == "train", feats]
    cur = df.loc[df["split"] == "test", feats]
    summary = drift_report(ref, cur, cfg.path("reports/drift.html"))
    pred = pd.read_parquet(cfg.path("reports/predictions_test.parquet"))
    policy, limit = simulate_policy(cfg, feats, df, pred)
    policy.to_csv(cfg.path("reports/tables/retraining_policy.csv"), index=False)
    cfg.path("reports/tables/retraining_policy.md").write_text(
        "# Retraining policy simulation (Test period, monthly)\n\n"
        "Drift score = mean normalised Wasserstein distance of the data-driven features (groups "
        "A-C) between a Test month and Train. Limit = "
        f"{cfg.monitoring.drift_quantile:.0%} quantile of the same score over Train months "
        f"(each vs Train without it) = {limit:.3f}.\n\n"
        f"Retrain if drift score > limit, OR rolling 60-day 80% coverage < "
        f"{0.8 - cfg.monitoring.coverage_drop:.0%}, OR rolling 60-day EBM PR-AUC < naive − "
        f"{cfg.monitoring.pr_auc_margin}.\n\n" + policy.to_markdown(index=False) + "\n",
        "utf-8",
    )
    mon = monitored_features(cfg, feats)
    drifted = {c: v for c, v in summary["columns"].items() if v["drifted"]}
    out = {
        "drift_share": summary["drift_share"],
        "n_drifted": summary["n_drifted"],
        "n_columns": summary["n_columns"],
        "monitored_drift_share": monitored_share(summary, mon),
        "n_monitored": len(mon),
        "drifted_columns": {c: f"{v['method']}: {v['score']:.3f}" for c, v in drifted.items()},
        "stable_columns": sorted(set(summary["columns"]) - set(drifted)),
        "monthly_drift_limit": limit,
        "retrain_months": policy.loc[policy["retrain"], "month"].tolist() if len(policy) else [],
    }
    cfg.path("reports/drift_summary.json").write_text(json.dumps(out, indent=2), "utf-8")
    print(
        f"[drift] drifted share {out['drift_share']:.0%} (monitored A-C: "
        f"{out['monitored_drift_share']:.0%}) -> reports/drift.html; "
        f"policy would retrain in: {out['retrain_months']}"
    )
    return out
