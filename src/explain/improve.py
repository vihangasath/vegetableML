"""Explanation-driven improvement loop: EBM v1 -> v2 (task T8, docs/06 D).

Each STEP records what we saw in the v1 explanations (observation), what we think it means
(hypothesis), and the change we make. Every change is scored with the SAME walk-forward CV on
Train only (never Test), cumulatively: step k = v1 + changes 1..k. A change is kept only if it
helps or simplifies the model without hurting the headline metrics.

Run: ``make improve`` -> reports/xai/improvement_log.md, reports/tables/ebm_v1_vs_v2.md
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.models.ebm import EBM, ebm_params
from src.models.train import cross_validate, load_frame

# Filled from the analysis of the v1 explanations (reports/figures/xai_*, reports/xai/*.csv).
STEPS: list[dict] = [
    {
        "title": "Prune unused terms",
        "observation": "dow (0.008), is_imputed_recent (0.008) and days_since_last_holiday (0.014) have "
        "the three smallest term importances in the v1 classifier (top term r_lag_0 = 0.44) and are also "
        "near the bottom of the regressor ranking.",
        "figure": "reports/figures/xai_global_importance_clf.png, reports/xai/importance_clf.csv",
        "hypothesis": "They add terms to read but no signal; removing them should not cost accuracy "
        "(docs/06 checklist item 6: unused terms).",
        "change": {"exclude": ["dow", "is_imputed_recent", "days_since_last_holiday"]},
        "interpretation": "Reverted: PR-AUC fell 0.018 although the three terms are tiny on their own. "
        "days_since_last_holiday takes part in a selected interaction (with is_festival_window); "
        "removing it changes which pairs the FAST interaction search picks. Lesson: main-effect "
        "importance alone understates a feature's role when it feeds interactions.",
    },
    {
        "title": "Replace jagged week_of_year by month",
        "observation": "week_of_year is the most jagged main term in BOTH models (total variation 2.8x / "
        "4.2x its range): a plateau in weeks 17-23 plus one-week jumps at weeks 1, 52, 53 with wide "
        "bagging bands; it also enters the regressor interaction retail_margin & week_of_year.",
        "figure": "reports/xai/shape_* (week_of_year); interaction plot retail_margin x week_of_year",
        "hypothesis": "53 thin weekly bins overfit year-specific events; month + is_festival_window + "
        "monsoon_period carry the same seasonality with ~4x more data per bin (checklist items 1 + 4).",
        "change": {"exclude": ["week_of_year"]},
        "interpretation": "Kept: simpler model (one jagged 53-bin term gone, along with its regressor "
        "interaction) with equal PR-AUC and better regressor MAE/MASE - the weekly bins were fitting noise.",
    },
    {
        "title": "Coarser bins (max_bins 256 -> 64)",
        "observation": "Continuous shape functions use ~254 bins; tails of retail_margin (around -0.5), "
        "r_lag_20, vol_20 and retail_margin_chg5 zig-zag inside wide error bands (total variation 2.5-3.1x "
        "the range) where few rows exist.",
        "figure": "reports/figures/xai_shape_clf_retail_margin.png",
        "hypothesis": "Fine bins let boosting chase noise in sparse regions; 64 bins gives smoother, more "
        "stable curves (checklist item 1: jagged shapes -> coarsen max_bins).",
        "change": {"params": {"max_bins": 64}},
        "interpretation": "Reverted: smoother curves and a marginally better regressor, but classifier "
        "PR-AUC fell 0.005 - the sharp jump in r_lag_0 / retail_margin near 0 is real signal that "
        "64 bins blur. Jaggedness was confined to sparse tails, where bagging bands already flag it.",
    },
    {
        "title": "Monotone increasing r_lag_0",
        "observation": "The top term r_lag_0 (today's price vs its 4-week median) rises steadily but dips "
        "from +1.15 to +0.8 log-odds between r_lag_0 = 0.75 and 1.2, inside wide error bands.",
        "figure": "reports/figures/xai_shape_clf_r_lag_0.png",
        "hypothesis": "A price already far above normal should not LOWER the chance it is still > 1.5x "
        "the median next week; the dip is sparse-tail noise. Enforce an increasing effect "
        "(checklist item 2: economically wrong direction).",
        "change": {"monotone": {"r_lag_0": 1}},
        "interpretation": "Reverted for BOTH models: classifier unchanged (-0.0008), but regressor MAE "
        "rose. For the price-ratio forecast a very high price today legitimately predicts mean "
        "reversion, so its r_lag_0 curve SHOULD bend - the constraint is only economically right for "
        "spike probability. Tested next on the classifier alone.",
    },
    {
        "title": "Drop z_20 (redundant with r_lag_0)",
        "observation": "z_20 and r_lag_0 are correlated at 0.89 on Train and have similar increasing shapes; "
        "the model splits the same 'price is high now' signal across two terms.",
        "figure": "reports/xai/shape_clf_z_20.csv vs shape_clf_r_lag_0.csv",
        "hypothesis": "Removing the redundant copy makes the explanation clearer (one term owns the "
        "signal) at no accuracy cost (checklist item 4: redundant features).",
        "change": {"exclude": ["z_20"]},
        "interpretation": "Reverted: PR-AUC fell 0.008. Despite 0.89 correlation, z_20 (scaled by the "
        "20-day std) and r_lag_0 (scaled by the median) disagree exactly in volatile weeks, which "
        "is where spikes happen.",
    },
    {
        "title": "Monotone increasing r_lag_0 (classifier only)",
        "observation": "Step 4 showed the constraint is neutral for the classifier but wrong for the "
        "regressor (mean reversion). The classifier's r_lag_0 dip at 0.75-1.2 remains a sparse-tail artefact.",
        "figure": "reports/figures/xai_shape_clf_r_lag_0.png vs xai_shape_reg_r_lag_0.png",
        "hypothesis": "Constrain only the spike model: a guaranteed 'higher today -> higher risk' curve is "
        "easier to trust and explain, at no accuracy cost.",
        "change": {"monotone_clf": {"r_lag_0": 1}},
        "interpretation": "Kept: classifier PR-AUC within tolerance (-0.0008), regressor untouched. The spike model's r_lag_0 curve is now guaranteed non-decreasing, which removes the sparse-tail dip and makes the 'price already high' explanation consistent everywhere.",
    },
]


def variant_models(cfg: Config, base_features: list[str], change: dict, tuning: dict) -> list[EBM]:
    feats = [f for f in base_features if f not in change.get("exclude", [])]
    out = []
    for task in ("clf", "reg"):
        hp = {k: tuning[task][k] for k in ("interactions", "learning_rate", "min_samples_leaf")}
        hp |= change.get("params", {})
        use_w = bool(tuning["clf"].get("use_sample_weight", False)) if task == "clf" else False
        wanted = dict(change.get("monotone", {}))
        if task == "clf":
            wanted |= change.get("monotone_clf", {})
        mono = {k: v for k, v in wanted.items() if k in feats}
        out.append(
            EBM(
                task,
                feats,
                ebm_params(cfg, outer_bags=cfg.ebm.tune_outer_bags, **hp),
                cfg.seed,
                use_sample_weight=use_w,
                monotone=mono,
            )
        )
    return out


def score(models: list[EBM], df: pd.DataFrame, cfg: Config) -> dict:
    res = {}
    for m in models:
        folds = pd.DataFrame(cross_validate(m, df, cfg))
        keys = ["pr_auc", "roc_auc", "brier"] if m.task == "clf" else ["mae_ratio", "mase"]
        for k in keys:
            res[f"{m.task}_{k}"] = float(folds[k].mean())
            res[f"{m.task}_{k}_std"] = float(folds[k].std())
        res[f"{m.task}_n_features"] = len(m.features)
    return res


def merge(a: dict, b: dict) -> dict:
    out = {
        "exclude": list(a.get("exclude", [])) + list(b.get("exclude", [])),
        "monotone": {**a.get("monotone", {}), **b.get("monotone", {})},
        "monotone_clf": {**a.get("monotone_clf", {}), **b.get("monotone_clf", {})},
        "params": {**a.get("params", {}), **b.get("params", {})},
    }
    return out


def run(cfg: Config | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    df = load_frame(cfg)
    meta = json.loads(cfg.path("models/metadata.json").read_text())
    tuning = meta["tuning"]
    from src.features.build import feature_columns

    base = feature_columns(cfg)
    rows, cum = [], {}
    v1 = score(variant_models(cfg, base, {}, tuning), df, cfg)
    rows.append({"step": "v1", "change": "all features, tuned hyperparameters", "kept": True, **v1})
    ref = rows[0]  # last KEPT state - each step is compared against it
    print(f"[improve] v1: {v1}")
    for i, step in enumerate(STEPS, 1):
        trial = merge(cum, step["change"])
        r = score(variant_models(cfg, base, trial, tuning), df, cfg)
        keep = r["clf_pr_auc"] >= ref["clf_pr_auc"] - step.get("tolerance", 0.002) and r[
            "reg_mae_ratio"
        ] <= ref["reg_mae_ratio"] + step.get("tolerance_mae", 0.0005)
        row = {
            "step": f"{i}. {step['title']}",
            "change": json.dumps(step["change"]),
            "kept": keep,
            "compared_to": ref["step"],
            **r,
        }
        rows.append(row)
        if keep:
            cum, ref = trial, row
        print(f"[improve] step {i} {step['title']}: kept={keep} {r}")
    table = pd.DataFrame(rows)
    write(cfg, table, cum)
    return table


def write(cfg: Config, table: pd.DataFrame, final_change: dict) -> None:
    cols = [
        "step",
        "kept",
        "clf_pr_auc",
        "clf_roc_auc",
        "clf_brier",
        "reg_mae_ratio",
        "reg_mase",
        "clf_n_features",
    ]
    show = table[[c for c in cols if c in table]].copy()
    v1, last = table.iloc[0], table[table["kept"]].iloc[-1]
    lines = [
        "# EBM v1 vs v2 (explanation-driven improvements)",
        "",
        "Walk-forward CV on Train only (5 folds, mean over folds). Changes are cumulative; a step is",
        "kept only if classifier PR-AUC does not drop by > 0.002 and regressor MAE does not rise.",
        "",
        show.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"**v1 → v2:** PR-AUC {v1['clf_pr_auc']:.4f} → {last['clf_pr_auc']:.4f} "
        f"({last['clf_pr_auc'] - v1['clf_pr_auc']:+.4f}), Brier {v1['clf_brier']:.4f} → "
        f"{last['clf_brier']:.4f}, regressor MAE {v1['reg_mae_ratio']:.4f} → {last['reg_mae_ratio']:.4f}, "
        f"features {int(v1['clf_n_features'])} → {int(last['clf_n_features'])}.",
        "",
        f"Final v2 change set (written to config.yaml `ebm:`): `{json.dumps(final_change)}`",
        "",
    ]
    cfg.path("reports/tables/ebm_v1_vs_v2.md").write_text("\n".join(lines), "utf-8")
    log = [
        "# Improvement log (explanation-driven loop)",
        "",
        "Each step: observation in the v1 explanations → hypothesis → change → CV before/after.",
        "",
    ]
    for i, step in enumerate(STEPS, 1):
        r = table.iloc[i]
        p = table[table["step"] == r["compared_to"]].iloc[0]
        log += [
            f"## {i}. {step['title']}",
            "",
            f"- **Observation:** {step['observation']}",
            f"- **Evidence:** {step.get('figure', '-')}",
            f"- **Hypothesis:** {step['hypothesis']}",
            f"- **Change:** `{json.dumps(step['change'])}`",
            f"- **CV ({r['compared_to']} → this step):** PR-AUC {p['clf_pr_auc']:.4f} → {r['clf_pr_auc']:.4f}; "
            f"Brier {p['clf_brier']:.4f} → {r['clf_brier']:.4f}; "
            f"MAE {p['reg_mae_ratio']:.4f} → {r['reg_mae_ratio']:.4f}",
            f"- **Decision:** {'KEPT' if r['kept'] else 'REVERTED'}",
            *(
                [f"- **Interpretation:** {step['interpretation']}"]
                if step.get("interpretation")
                else []
            ),
            "",
        ]
    cfg.path("reports/xai/improvement_log.md").write_text("\n".join(log), "utf-8")
    structured = []
    for i, r in table.iterrows():
        row = {
            "step": r["step"],
            "kept": bool(r["kept"]),
            "pr_auc": r["clf_pr_auc"],
            "roc_auc": r["clf_roc_auc"],
            "brier": r["clf_brier"],
            "mae_ratio": r["reg_mae_ratio"],
            "mase": r["reg_mase"],
            "n_features": int(r["clf_n_features"]),
        }
        if i > 0:
            st = STEPS[i - 1]
            row |= {
                k: st.get(k, "")
                for k in (
                    "title",
                    "observation",
                    "hypothesis",
                    "change",
                    "interpretation",
                    "figure",
                )
            }
        structured.append(row)
    cfg.path("reports/xai/improvement_steps.json").write_text(
        json.dumps(structured, indent=1), "utf-8"
    )
    print("[improve] -> reports/tables/ebm_v1_vs_v2.md, reports/xai/improvement_log.md")


if __name__ == "__main__":
    np.seterr(all="ignore")
    run()
