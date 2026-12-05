"""Post-hoc SHAP explanations of the Random Forest baseline, for comparison with EBM (docs/06 B).

Key contrast for the report/viva:
- EBM contributions are exact - the model IS a sum of per-term curves.
- SHAP values for a Random Forest *estimate* how a black box's prediction splits across
  features; with correlated features (r_lag_0, z_20, max_ratio_20 ...) the split can be
  unstable. We compare the two rankings with a Spearman correlation.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.config import Config  # noqa: E402


def _original_feature(name: str, features: list[str]) -> str:
    """Map a transformed column (num__x, cat__item_Beans, num__missingindicator_x) back to x."""
    base = name.split("__", 1)[-1].replace("missingindicator_", "")
    for f in sorted(features, key=len, reverse=True):
        if base == f or base.startswith(f + "_"):
            return f
    return base


def shap_importance(rf_model, rows: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    import shap

    prep, est = rf_model.pipe.named_steps["prep"], rf_model.pipe.named_steps["est"]
    X = prep.transform(rows[rf_model.features])
    names = list(prep.get_feature_names_out())
    sv = shap.TreeExplainer(est).shap_values(X, check_additivity=False)
    sv = np.asarray(sv)
    if sv.ndim == 3:  # (n, features, classes) -> spike class
        sv = sv[:, :, 1]
    orig = [_original_feature(n, rf_model.features) for n in names]
    per_col = pd.Series(np.abs(sv).mean(axis=0), index=orig)
    imp = per_col.groupby(level=0).sum().sort_values(ascending=False)
    return imp.rename("mean_abs_shap").rename_axis("feature").reset_index(), sv, orig


def ebm_feature_importance(ebm_imp: pd.DataFrame) -> pd.Series:
    """Per-feature EBM importance: main term + half of each interaction it takes part in."""
    out: dict[str, float] = {}
    for term, v in zip(ebm_imp["term"], ebm_imp["importance"], strict=True):
        feats = term.split(" & ")
        for f in feats:
            out[f] = out.get(f, 0.0) + v / len(feats)
    return pd.Series(out).sort_values(ascending=False)


def run(cfg: Config) -> dict:
    from src.models.ebm import load
    from src.models.train import load_frame

    df = load_frame(cfg)
    rf = load(cfg.path("models/baselines/random_forest_clf.pkl"))
    train = df[(df["split"] == "train") & df["y_spike"].notna()]
    sample = train.sample(n=min(1000, len(train)), random_state=cfg.seed)
    imp, sv, orig = shap_importance(rf, sample)
    xai = cfg.path("reports/xai")
    imp.to_csv(xai / "shap_rf_importance.csv", index=False)

    ebm_imp = pd.read_csv(xai / "importance_clf.csv")
    ebm_feat = ebm_feature_importance(ebm_imp)
    top = list(dict.fromkeys(ebm_feat.head(10).index.tolist() + imp["feature"].head(10).tolist()))
    shap_s = imp.set_index("feature")["mean_abs_shap"]
    # Two views: agreement over ALL features (broad ranking) and within the joint top features
    # (fine ordering, where correlated features make SHAP's credit split differ from EBM's).
    rho_all = spearmanr(ebm_feat, shap_s.reindex(ebm_feat.index).fillna(0)).statistic
    rho = spearmanr(ebm_feat.reindex(top).fillna(0), shap_s.reindex(top).fillna(0)).statistic
    pd.DataFrame({"ebm": ebm_feat, "shap_rf": shap_s.reindex(ebm_feat.index)}).to_csv(
        xai / "ebm_vs_shap_importance.csv"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, s, title, color in [
        (axes[0], ebm_feat.head(15), "EBM (exact, glass-box)", "#0072B2"),
        (axes[1], shap_s.head(15), "Random Forest (post-hoc SHAP)", "#D55E00"),
    ]:
        s = s.iloc[::-1]
        ax.barh(s.index, s.to_numpy(), color=color)
        ax.set(title=title, xlabel="mean |contribution|")
        ax.grid(alpha=0.3, axis="x")
    fig.suptitle(
        f"Feature importance: EBM vs SHAP on RF - Spearman rho all features {rho_all:.2f}, "
        f"within joint top features {rho:.2f}"
    )
    fig.tight_layout()
    fig.savefig(cfg.path("reports/figures/xai_ebm_vs_shap.png"), dpi=120)
    plt.close(fig)

    # SHAP beeswarm-style summary (top 12 original features, values = summed one-hot columns)
    feat_sv = pd.DataFrame(sv, columns=orig).T.groupby(level=0).sum().T
    order = shap_s.head(12).index[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, f in enumerate(order):
        vals = feat_sv[f].to_numpy()
        ax.scatter(
            vals,
            np.full(len(vals), i) + np.random.default_rng(0).normal(0, 0.08, len(vals)),
            s=4,
            alpha=0.4,
            color="#D55E00",
        )
    ax.set_yticks(range(len(order)), order)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set(
        title="SHAP values, Random Forest spike classifier (1,000 Train rows)",
        xlabel="SHAP value (impact on spike probability)",
    )
    fig.tight_layout()
    fig.savefig(cfg.path("reports/figures/xai_shap_rf_summary.png"), dpi=120)
    plt.close(fig)
    result = {
        "spearman_rho_all_features": float(rho_all),
        "spearman_rho_top_features": float(rho),
        "n_top_compared": len(top),
    }
    (xai / "ebm_vs_shap.json").write_text(json.dumps(result, indent=2), "utf-8")
    print(f"[explain] SHAP on RF: Spearman rho vs EBM all={rho_all:.2f}, top={rho:.2f}")
    return result
