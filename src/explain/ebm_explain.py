"""Glass-box explanations of the EBM (task T8, docs/06 A + C).

Because an EBM is additive,
    prediction (log-odds or log-ratio) = intercept + sum over terms of f_term(x)
every explanation below is EXACT - not an approximation like SHAP/LIME on a black box:
- global importance = mean |f_term(x)| over the training rows
- shape function    = the learned curve f_j itself (with bagging error bands)
- local explanation = the list of f_term(x) values for one row
- what-if           = change one input -> only the terms using it change, by a known amount
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config
from src.models.ebm import EBM


def _plt():
    """matplotlib is only needed to draw report figures, never when serving: import it lazily
    (it costs ~0.4 s at full CPU, ~15 s on a 0.1-CPU instance)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


CALENDAR_ITEM = {"item", "month", "week_of_year", "season", "monsoon_period"}


def intercept(model: EBM) -> float:
    return float(np.ravel(model.model.intercept_)[0])


def importances(model: EBM) -> pd.DataFrame:
    """Mean |contribution| per term (EBM's own term_importances), sorted."""
    imp = model.model.term_importances()
    df = pd.DataFrame({"term": model.model.term_names_, "importance": imp})
    df["kind"] = np.where(df["term"].str.contains(" & "), "interaction", "main")
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def term_contributions(model: EBM, rows: pd.DataFrame) -> pd.DataFrame:
    """Exact per-term contributions for each row (columns = term names)."""
    vals = model.model.eval_terms(rows[model.features])
    return pd.DataFrame(vals, columns=model.model.term_names_, index=rows.index)


def explain_row(model: EBM, row: pd.DataFrame) -> dict:
    """Local explanation for ONE row: intercept, per-term (value, contribution), prediction."""
    contrib = term_contributions(model, row).iloc[0]
    terms = []
    for term, c in contrib.items():
        feats = term.split(" & ")
        value = " & ".join(str(row.iloc[0][f]) for f in feats)
        terms.append({"term": term, "value": value, "contribution": float(c)})
    terms.sort(key=lambda t: -abs(t["contribution"]))
    raw = intercept(model) + float(contrib.sum())
    out = {"intercept": intercept(model), "contributions": terms, "raw_score": raw}
    out["prediction"] = 1 / (1 + np.exp(-raw)) if model.task == "clf" else raw
    return out


def what_if(model: EBM, row: pd.DataFrame, overrides: dict) -> dict:
    """Change some inputs; return base/new prediction and the exact change of every term."""
    new = row.copy()
    for k, v in overrides.items():
        new[k] = v
    a, b = term_contributions(model, row).iloc[0], term_contributions(model, new).iloc[0]
    delta = (b - a)[lambda s: s.abs() > 1e-12]
    base, newp = explain_row(model, row)["prediction"], explain_row(model, new)["prediction"]
    return {
        "base_prediction": float(base),
        "new_prediction": float(newp),
        "delta_by_term": {k: float(v) for k, v in delta.items()},
    }


def plain_language(expl: dict, top: int = 3) -> list[str]:
    """Short human-readable reasons from the strongest positive contributions."""
    phrases = []
    for t in [c for c in expl["contributions"] if c["contribution"] > 0][:top]:
        phrases.append(f"{t['term']} = {t['value']} (+{t['contribution']:.2f})")
    return phrases


# ------------------------------------------------------------------ shape functions


def shape_table(model: EBM, term: str) -> pd.DataFrame:
    """The learned curve of a MAIN term as a table: x, score, lower, upper (bagging bounds)."""
    i = model.model.term_names_.index(term)
    d = model.model.explain_global().data(i)
    names, scores = list(d["names"]), np.asarray(d["scores"], float)
    lo = np.asarray(d.get("lower_bounds", scores), float)
    hi = np.asarray(d.get("upper_bounds", scores), float)
    if len(names) == len(scores) + 1:  # continuous: bin edges -> use left edge + midpoint
        edges = np.asarray(names, float)
        return pd.DataFrame(
            {
                "x_left": edges[:-1],
                "x_right": edges[1:],
                "x": (edges[:-1] + edges[1:]) / 2,
                "score": scores,
                "lower": lo,
                "upper": hi,
            }
        )
    return pd.DataFrame({"x": [str(n) for n in names], "score": scores, "lower": lo, "upper": hi})


def plot_shape(tab: pd.DataFrame, term: str, task: str, path) -> None:
    plt = _plt()
    unit = "log-odds of spike" if task == "clf" else "log price ratio"
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    if "x_left" in tab:
        x = np.r_[tab["x_left"].to_numpy(), tab["x_right"].iloc[-1]]
        y = np.r_[tab["score"].to_numpy(), tab["score"].iloc[-1]]
        ax.step(x, y, where="post", color="#0072B2", lw=1.4)
        ax.fill_between(
            tab["x_left"],
            tab["lower"],
            tab["upper"],
            step="post",
            alpha=0.25,
            color="#56B4E9",
            label="bagging spread",
        )
    else:
        ax.bar(
            tab["x"],
            tab["score"],
            yerr=[tab["score"] - tab["lower"], tab["upper"] - tab["score"]],
            color="#0072B2",
            alpha=0.8,
            capsize=3,
        )
        ax.tick_params(axis="x", rotation=45)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(title=f"EBM shape function: {term}", xlabel=term, ylabel=f"contribution ({unit})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_interaction(model: EBM, term: str, path) -> None:
    plt = _plt()
    i = model.model.term_names_.index(term)
    d = model.model.explain_global().data(i)
    scores = np.asarray(d["scores"], float)
    left, right = list(d["left_names"]), list(d["right_names"])

    def labels(names, n):
        if len(names) == n + 1:
            e = np.asarray(names, float)
            return [f"{(a + b) / 2:.2g}" for a, b in zip(e[:-1], e[1:], strict=True)]
        return [str(x) for x in names]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    lim = np.nanmax(np.abs(scores)) or 1
    im = ax.imshow(scores.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
    a, b = term.split(" & ")
    lx, ly = labels(left, scores.shape[0]), labels(right, scores.shape[1])
    step_x = max(1, len(lx) // 10)
    ax.set_xticks(range(0, len(lx), step_x), lx[::step_x], rotation=45, fontsize=7)
    ax.set_yticks(range(len(ly)), ly, fontsize=7)
    ax.set(title=f"EBM interaction: {term}", xlabel=a, ylabel=b)
    fig.colorbar(im, ax=ax, label="contribution")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def seasonal_profile(model: EBM, rows: pd.DataFrame) -> pd.DataFrame:
    """Mean contribution of item + calendar terms by (item, month): 'when does it spike?'."""
    contrib = term_contributions(model, rows)
    cols = [t for t in contrib.columns if set(t.split(" & ")) <= CALENDAR_ITEM]
    prof = contrib[cols].sum(axis=1).groupby([rows["item"], rows["month"]]).mean()
    return prof.unstack("month")


def plot_seasonal(prof: pd.DataFrame, path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    lim = np.nanmax(np.abs(prof.to_numpy())) or 1
    im = ax.imshow(prof.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_xticks(range(prof.shape[1]), [str(m) for m in prof.columns])
    ax.set_yticks(range(prof.shape[0]), prof.index)
    ax.set(title="Seasonal spike profile (item + calendar terms, EBM classifier)", xlabel="Month")
    fig.colorbar(im, ax=ax, label="log-odds contribution")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_importance(imp: pd.DataFrame, title: str, path, top: int = 20) -> None:
    plt = _plt()
    t = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = np.where(t["kind"] == "interaction", "#E69F00", "#0072B2")
    ax.barh(t["term"], t["importance"], color=colors)
    ax.set(title=title, xlabel="mean |contribution| on Train")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(cfg: Config) -> dict:
    """Pipeline step ``explain``: global/shape/interaction/seasonal outputs for both EBMs."""
    from src.models.ebm import load
    from src.models.train import load_frame

    df = load_frame(cfg)
    train = df[df["split"] == "train"]
    fig_dir, xai = cfg.path("reports/figures"), cfg.path("reports/xai")
    fig_dir.mkdir(parents=True, exist_ok=True)
    xai.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in ("clf", "reg"):
        model = load(cfg.path(f"models/ebm_{task}.pkl"))
        imp = importances(model)
        imp.to_csv(xai / f"importance_{task}.csv", index=False)
        label = "spike classifier" if task == "clf" else "price-ratio regressor"
        plot_importance(
            imp, f"EBM {label}: term importance", fig_dir / f"xai_global_importance_{task}.png"
        )
        mains = imp[imp["kind"] == "main"]["term"].head(10).tolist()
        for term in mains:
            tab = shape_table(model, term)
            tab.to_csv(xai / f"shape_{task}_{term}.csv", index=False)
            plot_shape(tab, term, task, fig_dir / f"xai_shape_{task}_{term}.png")
        pairs = imp[imp["kind"] == "interaction"]["term"].head(3).tolist()
        for term in pairs:
            safe = term.replace(" & ", "_x_")
            plot_interaction(model, term, fig_dir / f"xai_interaction_{task}_{safe}.png")
        summary[task] = {"top_terms": imp.head(10)["term"].tolist(), "n_terms": len(imp)}
        if task == "clf":
            prof = seasonal_profile(model, train)
            prof.to_csv(xai / "seasonal_profile.csv")
            plot_seasonal(prof, fig_dir / "xai_seasonal_profile.png")
    print(f"[explain] EBM explanations -> {fig_dir}, {xai}")
    return summary
