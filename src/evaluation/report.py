"""Final Test evaluation (task T9) + evaluation gate (docs/05).

Run ONCE, after every choice (features, hyperparameters, thresholds, conformal q) is frozen on
Train/Calibration. Produces reports/metrics.json, reports/tables/test_*.md, figures and
reports/predictions_test.parquet (used by the API and UI).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    mean_absolute_error,
    precision_recall_curve,
    roc_curve,
)

from src.config import Config  # noqa: E402
from src.evaluation.cv import label_dates  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    classification_metrics,
    confusion,
    event_metrics,
    interval_metrics,
    regression_metrics,
)
from src.models import conformal  # noqa: E402
from src.models.base import labelled  # noqa: E402
from src.models.ebm import load  # noqa: E402

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
NICE = {
    "ebm": "EBM",
    "naive_persistence": "Naive persistence",
    "seasonal_naive": "Seasonal naive",
    "logistic": "Logistic regression",
    "svm_rbf": "SVM (RBF)",
    "random_forest": "Random forest",
    "linear": "Linear regression",
    "ridge": "Ridge regression",
    "svr_rbf": "SVR (RBF)",
}


def _name(key: str) -> str:
    return NICE.get(key.rsplit("_", 1)[0], key)


def load_all(cfg: Config) -> tuple[dict, dict]:
    meta = json.loads(cfg.path("models/metadata.json").read_text())
    models = {k: load(cfg.path(v["artifact"])) for k, v in meta["models"].items()}
    return meta, models


def best_baseline(cfg: Config, task: str) -> str:
    """Best non-EBM model by CV mean (PR-AUC for clf, MAE for reg)."""
    cv = pd.read_csv(cfg.path("reports/cv_results.csv"))
    r = cv[(cv["task"] == task) & (cv["model"] != "ebm")]
    key = "pr_auc" if task == "clf" else "mae_ratio"
    means = (
        r.groupby(["model", "params"])[key]
        .mean()
        .groupby("model")
        .agg("max" if task == "clf" else "min")
    )
    best = means.idxmax() if task == "clf" else means.idxmin()
    return f"{best}_{task}"


# ------------------------------------------------------------------ bootstrap


def block_bootstrap(frame: pd.DataFrame, stat, n: int, seed: int) -> dict:
    """Resample whole ISO weeks with replacement (keeps within-week dependence) -> 95% CI."""
    weeks = frame["date"].dt.strftime("%G-%V")
    groups = {w: idx for w, idx in frame.groupby(weeks).groups.items()}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys), replace=True)
        idx = np.concatenate([groups[keys[i]] for i in pick])
        v = stat(frame.loc[idx])
        if np.isfinite(v):
            vals.append(v)
    vals = np.asarray(vals)
    return {
        "estimate": float(stat(frame)),
        "ci95": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))],
        "p_le_0": float(np.mean(vals <= 0)),
        "n_resamples": len(vals),
    }


# ------------------------------------------------------------------ main


def evaluate(cfg: Config, block: str = "test") -> dict:
    """Evaluate the frozen models on ``block`` ("test" for the real, once-only evaluation;
    "calib" only to smoke-test this code without peeking at Test)."""
    from src.explain.ebm_explain import term_contributions
    from src.models.train import load_frame

    df = load_frame(cfg)
    meta, models = load_all(cfg)
    test = df[df["split"] == block].copy()
    clf_rows, reg_rows = labelled(test, "clf").copy(), labelled(test, "reg").copy()
    h = cfg.targets.horizon
    out: dict = {"classification": {}, "regression": {}, "per_item": {}, "slices": {}}

    # ---- classification
    scores = {}
    for key, m in models.items():
        if m.task != "clf":
            continue
        s = m.predict(clf_rows)
        thr = meta["models"][key]["threshold"]
        pred = (s >= thr).astype(int)
        scores[key] = (s, pred)
        res = classification_metrics(clf_rows["y_spike"], s, pred, m.probabilistic)
        res |= event_metrics(clf_rows.assign(pred=pred), h)
        res |= confusion(clf_rows["y_spike"], pred)
        res["threshold"] = thr
        out["classification"][key] = res

    # ---- regression
    preds = {}
    naive = reg_rows["r_lag_0"].fillna(0)
    for key, m in models.items():
        if m.task != "reg":
            continue
        p = m.predict(reg_rows)
        preds[key] = p
        out["regression"][key] = regression_metrics(
            reg_rows["y_ratio"], p, reg_rows["m_t"], reg_rows["p_t"], naive
        )

    # ---- conformal (static + adaptive) on the EBM regressor
    conf = conformal.load(cfg.path("models/conformal.pkl"))
    ebm_pred = preds["ebm_reg"]
    cov: dict = {"static": {}, "adaptive": {}, "by_item": {}, "by_month": {}}
    bands = {}
    for a in cfg.conformal.alphas:
        lo, hi = conformal.intervals(conf, ebm_pred, a)
        aci = conformal.adaptive_intervals(
            reg_rows, ebm_pred, conf, a, cfg.conformal.adaptive_gamma, h
        )
        bands[a] = (lo, hi, aci["lo"].to_numpy(), aci["hi"].to_numpy())
        y = reg_rows["y_ratio"].to_numpy()
        m_t = reg_rows["m_t"].to_numpy()
        st = interval_metrics(y, lo, hi, a)
        st["mean_width_rs"] = float(np.mean(m_t * (np.exp(hi) - np.exp(lo))))
        ad = interval_metrics(y, aci["lo"], aci["hi"], a)
        ad["mean_width_rs"] = float(np.mean(m_t * (np.exp(aci["hi"]) - np.exp(aci["lo"]))))
        cov["static"][str(1 - a)] = st
        cov["adaptive"][str(1 - a)] = ad
        inside = (y >= lo) & (y <= hi)
        cov["by_item"][str(1 - a)] = (
            pd.Series(inside).groupby(reg_rows["item"].to_numpy()).mean().round(3).to_dict()
        )
        cov["by_month"][str(1 - a)] = (
            pd.Series(inside)
            .groupby(reg_rows["date"].dt.strftime("%Y-%m").to_numpy())
            .mean()
            .round(3)
            .to_dict()
        )
    out["conformal"] = cov | {"calibration_q": {str(k): v for k, v in conf["q"].items()}}

    # ---- bootstrap: EBM minus best baseline
    bb_clf, bb_reg = best_baseline(cfg, "clf"), best_baseline(cfg, "reg")
    f = clf_rows[["date", "y_spike"]].assign(e=scores["ebm_clf"][0], b=scores[bb_clf][0])
    g = reg_rows[["date", "y_ratio"]].assign(e=ebm_pred, b=preds[bb_reg])
    out["bootstrap"] = {
        "best_baseline_clf": bb_clf,
        "best_baseline_reg": bb_reg,
        "pr_auc_diff_ebm_minus_baseline": block_bootstrap(
            f,
            lambda d: (
                average_precision_score(d["y_spike"], d["e"])
                - average_precision_score(d["y_spike"], d["b"])
            ),
            1000,
            cfg.seed,
        ),
        "mae_diff_ebm_minus_baseline": block_bootstrap(
            g,
            lambda d: (
                mean_absolute_error(d["y_ratio"], d["e"])
                - mean_absolute_error(d["y_ratio"], d["b"])
            ),
            1000,
            cfg.seed,
        ),
    }

    # ---- slices: Ditwah aftermath, festival windows, per item
    def slice_metrics(mask_c, mask_r) -> dict:
        if mask_c.sum() == 0 or mask_r.sum() == 0:
            return {"rows": 0}
        res = {}
        for key in ("ebm", bb_clf.rsplit("_", 1)[0]):
            s, p = scores[f"{key}_clf"]
            yc = clf_rows["y_spike"].to_numpy(int)[mask_c]
            res[f"{key}_pr_auc"] = (
                float(average_precision_score(yc, s[mask_c])) if yc.sum() else np.nan
            )
            res[f"{key}_recall"] = float((p[mask_c] * yc).sum() / max(yc.sum(), 1))
        for key in ("ebm", bb_reg.rsplit("_", 1)[0]):
            res[f"{key}_mae_ratio"] = float(
                mean_absolute_error(reg_rows["y_ratio"][mask_r], preds[f"{key}_reg"][mask_r])
            )
        res["rows"] = int(mask_c.sum())
        res["spike_rate"] = float(clf_rows["y_spike"][mask_c].mean())
        lo, hi = bands[0.2][0], bands[0.2][1]
        yr = reg_rows["y_ratio"].to_numpy()
        res["coverage_80"] = float(np.mean(((yr >= lo) & (yr <= hi))[mask_r]))
        return res

    cm, rm = clf_rows["post_ditwah"].to_numpy() == 1, reg_rows["post_ditwah"].to_numpy() == 1
    out["slices"]["post_ditwah"] = slice_metrics(cm, rm)
    out["slices"]["rest_of_test"] = slice_metrics(~cm, ~rm)
    cf, rf = (
        clf_rows["is_festival_window"].to_numpy() == 1,
        reg_rows["is_festival_window"].to_numpy() == 1,
    )
    out["slices"]["festival"] = slice_metrics(cf, rf)
    out["slices"]["normal_weeks"] = slice_metrics(~cf, ~rf)
    for item in sorted(clf_rows["item"].unique()):
        out["per_item"][item] = slice_metrics(
            clf_rows["item"].to_numpy() == item, reg_rows["item"].to_numpy() == item
        )

    # ---- predictions file for API/UI
    ebm_clf = models["ebm_clf"]
    contrib = term_contributions(ebm_clf, test)
    top3 = contrib.apply(
        lambda r: "; ".join(
            f"{t} ({v:+.2f})" for t, v in r[r > 0].sort_values(ascending=False).head(3).items()
        ),
        axis=1,
    )
    pt = test[
        ["date", "item", "split", "p_t", "m_t", "p_future", "y_spike", "y_ratio", "post_ditwah"]
    ].copy()
    pt["label_date"] = label_dates(test["date"], h)
    pt["spike_probability"] = ebm_clf.predict(test)
    pt["spike_flag"] = (pt["spike_probability"] >= meta["models"]["ebm_clf"]["threshold"]).astype(
        int
    )
    pt["ratio_pred"] = models["ebm_reg"].predict(test)
    pt["price_forecast"] = pt["m_t"] * np.exp(pt["ratio_pred"])
    for a in cfg.conformal.alphas:
        lvl = int(round((1 - a) * 100))
        lo, hi = conformal.intervals(conf, pt["ratio_pred"].to_numpy(), a)
        pt[f"lo_{lvl}"], pt[f"hi_{lvl}"] = pt["m_t"] * np.exp(lo), pt["m_t"] * np.exp(hi)
    pt["top_reasons"] = top3
    # adaptive (ACI) 80% band, in price space, for the dashboard's rolling-coverage view
    m_reg = reg_rows["m_t"]
    pt["lo_80_aci"] = (m_reg * np.exp(pd.Series(bands[0.2][2], index=reg_rows.index))).reindex(
        pt.index
    )
    pt["hi_80_aci"] = (m_reg * np.exp(pd.Series(bands[0.2][3], index=reg_rows.index))).reindex(
        pt.index
    )
    pt.to_parquet(cfg.path("reports/predictions_test.parquet"), index=False)
    export_curves(cfg, clf_rows, scores)

    figures(cfg, clf_rows, reg_rows, scores, preds, bands, models, pt)
    tables(cfg, out)
    return out


# ------------------------------------------------------------------ tables + figures


def tables(cfg: Config, out: dict) -> None:
    t = cfg.path("reports/tables")
    c = pd.DataFrame(out["classification"]).T
    ccols = [
        "pr_auc",
        "roc_auc",
        "f1",
        "f2",
        "precision",
        "recall",
        "mcc",
        "brier",
        "ece",
        "event_recall",
        "median_lead_days",
        "false_alarms_per_item_month",
        "threshold",
    ]
    c = c[[x for x in ccols if x in c]].sort_values("pr_auc", ascending=False)
    c.index = [_name(i) for i in c.index]
    r = pd.DataFrame(out["regression"]).T
    rcols = [
        "mae_ratio",
        "rmse_ratio",
        "mase",
        "mae_rs",
        "rmse_rs",
        "mape",
        "smape",
        "r2",
        "directional_accuracy",
    ]
    r = r[rcols].sort_values("mae_ratio")
    r.index = [_name(i) for i in r.index]
    head = f"Test block {cfg.splits.test_start} -> {cfg.splits.test_end}, evaluated once.\n\n"
    (t / "test_classification.md").write_text(
        "# Test - spike warning\n\n" + head + c.to_markdown(floatfmt=".3f") + "\n", "utf-8"
    )
    (t / "test_regression.md").write_text(
        "# Test - price ratio forecast\n\n" + head + r.to_markdown(floatfmt=".3f") + "\n", "utf-8"
    )
    c.to_csv(t / "test_classification.csv")
    r.to_csv(t / "test_regression.csv")
    items = pd.DataFrame(out["per_item"]).T
    (t / "test_by_item.md").write_text(
        "# Test - per vegetable (EBM vs best baseline)\n\n"
        + items.to_markdown(floatfmt=".3f")
        + "\n",
        "utf-8",
    )
    sl = pd.DataFrame(out["slices"]).T
    (t / "test_slices.md").write_text(
        "# Test - stress-test slices\n\nCyclone Ditwah aftermath "
        f"({cfg.features.ditwah_window[0]} -> {cfg.features.ditwah_window[1]}) vs rest; "
        "festival windows vs normal weeks.\n\n" + sl.to_markdown(floatfmt=".3f") + "\n",
        "utf-8",
    )
    cv = out["conformal"]
    rows = []
    for lvl in cv["static"]:
        for kind in ("static", "adaptive"):
            m = cv[kind][lvl]
            rows.append(
                {
                    "target": lvl,
                    "method": kind,
                    "coverage": m["coverage"],
                    "mean_width_ratio": m["mean_width"],
                    "mean_width_rs": m["mean_width_rs"],
                    "winkler": m["winkler"],
                }
            )
    cov = pd.DataFrame(rows)
    by_item = pd.DataFrame(cv["by_item"])
    (t / "conformal_coverage.md").write_text(
        "# Conformal coverage on Test (EBM regressor)\n\n"
        + cov.to_markdown(index=False, floatfmt=".3f")
        + "\n\nStatic coverage by item:\n\n"
        + by_item.to_markdown(floatfmt=".3f")
        + "\n",
        "utf-8",
    )


def _thin(*arrays, n: int = 160):
    """Downsample parallel curve arrays to ~n evenly spaced points (keeps first and last)."""
    k = len(arrays[0])
    idx = np.unique(np.linspace(0, k - 1, min(n, k)).astype(int))
    return [np.round(np.asarray(a, float)[idx], 4).tolist() for a in arrays]


def export_curves(cfg: Config, clf_rows, scores) -> None:
    """PR / ROC / calibration curves per classifier -> reports/curves.json (dashboard charts)."""
    y = clf_rows["y_spike"].to_numpy(int)
    out = {"base_rate": float(y.mean()), "models": {}}
    for key, (s, _) in scores.items():
        p, r, _ = precision_recall_curve(y, s)
        fpr, tpr, _ = roc_curve(y, s)
        entry = {
            "name": _name(key),
            "pr": dict(zip(("recall", "precision"), _thin(r, p), strict=True)),
            "roc": dict(zip(("fpr", "tpr"), _thin(fpr, tpr), strict=True)),
        }
        probabilistic = key not in ("naive_persistence_clf", "seasonal_naive_clf")
        if probabilistic:
            fr, mp = calibration_curve(y, s, n_bins=10, strategy="quantile")
            entry["calibration"] = {
                "predicted": np.round(mp, 4).tolist(),
                "observed": np.round(fr, 4).tolist(),
            }
        out["models"][key] = entry
    cfg.path("reports/curves.json").write_text(json.dumps(out), encoding="utf-8")


def figures(cfg, clf_rows, reg_rows, scores, preds, bands, models, pt) -> None:
    fig_dir = cfg.path("reports/figures")
    y = clf_rows["y_spike"].to_numpy(int)
    order = sorted(scores, key=lambda k: -average_precision_score(y, scores[k][0]))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, k in enumerate(order):
        p, r, _ = precision_recall_curve(y, scores[k][0])
        axes[0].plot(
            r,
            p,
            color=PALETTE[i % 7],
            lw=2 if k == "ebm_clf" else 1,
            label=f"{_name(k)} (AP {average_precision_score(y, scores[k][0]):.2f})",
        )
        fpr, tpr, _ = roc_curve(y, scores[k][0])
        axes[1].plot(fpr, tpr, color=PALETTE[i % 7], lw=2 if k == "ebm_clf" else 1, label=_name(k))
    axes[0].axhline(y.mean(), color="grey", ls=":", label=f"base rate {y.mean():.2f}")
    axes[0].set(title="Precision-recall (Test)", xlabel="Recall", ylabel="Precision")
    axes[1].plot([0, 1], [0, 1], color="grey", ls=":")
    axes[1].set(title="ROC (Test)", xlabel="False positive rate", ylabel="True positive rate")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "test_pr_roc.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, k in enumerate(["ebm_clf", "random_forest_clf", "logistic_clf"]):
        if k in scores:
            fr, mp = calibration_curve(y, scores[k][0], n_bins=10, strategy="quantile")
            ax.plot(mp, fr, marker="o", color=PALETTE[i], label=_name(k))
    ax.plot([0, 1], [0, 1], color="grey", ls=":", label="perfect calibration")
    ax.set(
        title="Calibration (Test)",
        xlabel="Mean predicted probability",
        ylabel="Observed spike rate",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "test_calibration.png", dpi=120)
    plt.close(fig)

    cmx = pd.crosstab(clf_rows["y_spike"].astype(int), scores["ebm_clf"][1]).reindex(
        index=[0, 1], columns=[0, 1], fill_value=0
    )
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cmx.to_numpy(), cmap="Blues")
    for (i, j), v in np.ndenumerate(cmx.to_numpy()):
        ax.text(j, i, f"{v}\n({v / cmx.to_numpy()[i].sum():.0%})", ha="center", va="center")
    ax.set_xticks([0, 1], ["no warning", "warning"])
    ax.set_yticks([0, 1], ["no spike", "spike"])
    ax.set(title="EBM confusion matrix (Test)", xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    fig.savefig(fig_dir / "test_confusion_ebm.png", dpi=120)
    plt.close(fig)

    # forecast vs actual per item, at the label date
    items = sorted(pt["item"].unique())
    fig, axes = plt.subplots(len(items), 1, figsize=(11, 2.6 * len(items)), sharex=True)
    for ax, item in zip(np.atleast_1d(axes), items, strict=True):
        d = pt[(pt["item"] == item) & pt["label_date"].notna()].sort_values("label_date")
        ax.fill_between(
            d["label_date"],
            d["lo_90"],
            d["hi_90"],
            color="#56B4E9",
            alpha=0.25,
            label="90% interval",
        )
        ax.fill_between(
            d["label_date"],
            d["lo_80"],
            d["hi_80"],
            color="#0072B2",
            alpha=0.3,
            label="80% interval",
        )
        ax.plot(d["label_date"], d["price_forecast"], color="#0072B2", lw=1, label="EBM forecast")
        ax.plot(d["label_date"], d["p_future"], color="black", lw=1, label="actual")
        for dt in d.loc[d["y_spike"] == 1, "label_date"]:
            ax.axvspan(
                dt - pd.Timedelta(hours=12),
                dt + pd.Timedelta(hours=12),
                color="#D55E00",
                alpha=0.15,
                lw=0,
            )
        ax.set(
            ylabel="Rs./kg", title=f"{item}: 1-week-ahead forecast vs actual (spike days shaded)"
        )
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "test_forecast_vs_actual.png", dpi=110)
    plt.close(fig)

    # rolling coverage, static vs adaptive (80%)
    lo, hi, alo, ahi = bands[0.2]
    yr = reg_rows["y_ratio"].to_numpy()
    cov = pd.DataFrame(
        {
            "date": reg_rows["date"].to_numpy(),
            "static": (yr >= lo) & (yr <= hi),
            "adaptive": (yr >= alo) & (yr <= ahi),
        }
    )
    daily = cov.groupby("date")[["static", "adaptive"]].mean().rolling(20, min_periods=5).mean()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(daily.index, daily["static"], color="#0072B2", label="static split conformal")
    ax.plot(daily.index, daily["adaptive"], color="#D55E00", label="adaptive (ACI)")
    ax.axhline(0.8, color="grey", ls="--", label="target 80%")
    ax.set(
        title="80% interval coverage on Test (rolling 20 trading days)",
        ylabel="coverage",
        ylim=(0, 1.02),
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "test_coverage_over_time.png", dpi=120)
    plt.close(fig)

    # CV metric bars with error bars
    cv = pd.read_csv(cfg.path("reports/tables/cv_classification.csv"))
    cv = cv.sort_values("pr_auc_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    colors = ["#0072B2" if m == "ebm" else "#999999" for m in cv["model"]]
    ax.bar(
        [NICE.get(m, m) for m in cv["model"]],
        cv["pr_auc_mean"],
        yerr=cv["pr_auc_std"],
        color=colors,
        capsize=4,
    )
    ax.set(title="Walk-forward CV PR-AUC (mean ± std over 5 folds)", ylabel="PR-AUC")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(fig_dir / "cv_pr_auc_bars.png", dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ gate


def gate(cfg: Config) -> dict:
    """CI evaluation gate (docs/05): computed from walk-forward CV + calibration holdout only."""
    cv = pd.read_csv(cfg.path("reports/cv_results.csv"))
    meta = json.loads(cfg.path("models/metadata.json").read_text())
    ebm_clf = json.dumps(meta["tuning"]["clf"], sort_keys=True)
    ebm_reg = json.dumps(meta["tuning"]["reg"], sort_keys=True)

    def mean_of(model, task, key, params=None):
        r = cv[(cv["model"] == model) & (cv["task"] == task)]
        if params is not None:
            r = r[r["params"].apply(lambda p: json.dumps(json.loads(p), sort_keys=True)) == params]
        return float(r[key].mean())

    ebm_pr = mean_of("ebm", "clf", "pr_auc", ebm_clf)
    naive_pr = mean_of("naive_persistence", "clf", "pr_auc")
    mase = mean_of("ebm", "reg", "mase", ebm_reg)
    cov = float(meta["conformal"]["holdout_coverage"]["0.2"])
    g = cfg.gate
    checks = {
        "ebm_prauc_beats_naive": {
            "ebm": ebm_pr,
            "naive": naive_pr,
            "pass": ebm_pr - naive_pr >= g.min_prauc_gain_over_naive,
        },
        "ebm_mase_below_max": {"mase": mase, "max": g.max_mase, "pass": mase < g.max_mase},
        "calib_coverage_80": {
            "coverage": cov,
            "min": g.min_calib_coverage_80,
            "pass": cov >= g.min_calib_coverage_80,
        },
    }
    checks["passed"] = all(c["pass"] for c in checks.values())
    return checks


def run(cfg: Config) -> dict:
    """Pipeline step ``evaluate``: Test metrics + gate -> reports/metrics.json."""
    out = evaluate(cfg)
    out["gate"] = gate(cfg)
    meta = json.loads(cfg.path("models/metadata.json").read_text())
    out["model_version"] = meta["model_version"]
    out["calibration"] = {k: v.get("calib") for k, v in meta["models"].items()}
    out["cv_summary"] = {
        task: pd.read_csv(cfg.path(f"reports/tables/{name}.csv")).to_dict(orient="records")
        for task, name in (("clf", "cv_classification"), ("reg", "cv_regression"))
    }
    path = cfg.path("reports/metrics.json")
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    e = out["classification"]["ebm_clf"]
    print(
        f"[evaluate] Test EBM PR-AUC {e['pr_auc']:.3f}, event recall {e['event_recall']:.2f}; "
        f"gate passed={out['gate']['passed']} -> {path}"
    )
    return out
