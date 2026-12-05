"""Monitoring (task T12, docs/07 sections 6-7): data drift + retraining-policy simulation.

1. Evidently data-drift report: reference = Train features, current = Test features
   -> reports/drift.html + reports/drift_summary.json (share of drifted features).
2. Retraining policy, demonstrated on the historical Test period in monthly batches. A retrain
   would be triggered when ANY of:
     - drifted-feature share  > policy.drift_share
     - rolling 60-day 80% coverage < target - policy.coverage_drop
     - rolling PR-AUC of EBM < rolling PR-AUC of naive persistence
   There is no new data in this project, so the policy is *simulated*, not live.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import Config


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, html_path) -> dict:
    """Run Evidently's DataDriftPreset; return {drift_share, n_drifted, n_columns, columns}."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    snap = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    if html_path is not None:
        snap.save_html(str(html_path))
    res = snap.dict()["metrics"]
    summary = {"drift_share": np.nan, "n_drifted": np.nan, "columns": {}}
    for m in res:
        name, val = m["metric_name"], m["value"]
        if name.startswith("DriftedColumnsCount"):
            summary["drift_share"] = float(val["share"])
            summary["n_drifted"] = int(val["count"])
        elif name.startswith("ValueDrift"):
            col = name.split("column=")[1].split(",")[0].rstrip(")")
            summary["columns"][col] = float(val)  # p-value / distance (method-dependent)
    summary["n_columns"] = reference.shape[1]
    return summary


def simulate_policy(
    cfg: Config, feats: list[str], df: pd.DataFrame, pred: pd.DataFrame
) -> pd.DataFrame:
    """Month-by-month over Test: would the retraining policy have fired?"""
    p = cfg.monitoring
    ref = df.loc[df["split"] == "train", feats]
    rows = []
    for month, g in pred.groupby(pred["date"].dt.to_period("M")):
        cur = df.loc[(df["split"] == "test") & (df["date"].dt.to_period("M") == month), feats]
        if len(cur) < 20:
            continue
        d = drift_report(ref, cur, None)["drift_share"]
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
        if d > p.drift_share:
            reasons.append("drift")
        if cov < 0.8 - p.coverage_drop:
            reasons.append("coverage")
        if has_pos and ebm_ap < naive_ap:
            reasons.append("below_naive")
        rows.append(
            {
                "month": str(month),
                "drift_share": round(d, 3),
                "coverage80_60d": round(cov, 3),
                "ebm_pr_auc_60d": round(ebm_ap, 3),
                "naive_pr_auc_60d": round(naive_ap, 3),
                "retrain": bool(reasons),
                "reasons": ",".join(reasons),
            }
        )
    return pd.DataFrame(rows)


def run(cfg: Config) -> dict:
    from src.models.train import load_frame, model_features

    df = load_frame(cfg)
    feats = model_features(cfg)
    ref = df.loc[df["split"] == "train", feats]
    cur = df.loc[df["split"] == "test", feats]
    summary = drift_report(ref, cur, cfg.path("reports/drift.html"))
    pred = pd.read_parquet(cfg.path("reports/predictions_test.parquet"))
    policy = simulate_policy(cfg, feats, df, pred)
    policy.to_csv(cfg.path("reports/tables/retraining_policy.csv"), index=False)
    cfg.path("reports/tables/retraining_policy.md").write_text(
        "# Retraining policy simulation (Test period, monthly)\n\n"
        f"Trigger: drifted-feature share > {cfg.monitoring.drift_share:.0%}, OR rolling 60-day 80% "
        f"coverage < {0.8 - cfg.monitoring.coverage_drop:.0%}, OR rolling EBM PR-AUC < naive.\n\n"
        + policy.to_markdown(index=False)
        + "\n",
        "utf-8",
    )
    top = sorted(summary["columns"].items(), key=lambda kv: kv[1])[:10]
    out = {
        "drift_share": summary["drift_share"],
        "n_drifted": summary["n_drifted"],
        "n_columns": summary["n_columns"],
        "most_drifted": dict(top),
        "retrain_months": policy.loc[policy["retrain"], "month"].tolist() if len(policy) else [],
    }
    cfg.path("reports/drift_summary.json").write_text(json.dumps(out, indent=2), "utf-8")
    print(
        f"[drift] drifted share {out['drift_share']:.0%} -> reports/drift.html; "
        f"policy would retrain in: {out['retrain_months']}"
    )
    return out
