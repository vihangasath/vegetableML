"""Training orchestration (tasks T5-T7).

Stages (all on Train/Calibration only - the Test block is never touched here):
1. ``cv``    walk-forward CV of every baseline + the EBM tuning grid -> reports/cv_results.csv,
             reports/tables/cv_classification.md, cv_regression.md, models/tuning.json
2. ``final`` fit the best variant of each model on Train, choose decision thresholds on
             Calibration, conformalize the EBM regressor on Calibration -> models/
"""

from __future__ import annotations

import copy
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import tracking
from src.config import Config
from src.evaluation.cv import describe_folds, walk_forward_folds
from src.evaluation.metrics import (
    best_f1_threshold,
    classification_metrics,
    precision_threshold,
    regression_metrics,
)
from src.features.build import feature_columns
from src.models import conformal
from src.models.base import Model, labelled, target
from src.models.baselines import (
    Persistence,
    SeasonalNaive,
    add_seasonal_naive,
    baseline_grid,
    naive_threshold_score,
)
from src.models.ebm import EBM, ebm_params, save

CLF_KEY, REG_KEY = "pr_auc", "mae_ratio"
NAIVE = ("naive_persistence", "seasonal_naive")


# ------------------------------------------------------------------ data


def load_frame(cfg: Config) -> pd.DataFrame:
    df = pd.read_parquet(cfg.path("data/processed/features.parquet"))
    return add_seasonal_naive(df)


def model_features(cfg: Config) -> list[str]:
    """Feature set for the CURRENT model version (v2 removes ``ebm.exclude_features``)."""
    return [f for f in feature_columns(cfg) if f not in cfg.ebm.exclude_features]


def cv_decision_threshold(model: Model, cfg: Config) -> float:
    """Threshold for thresholded CV metrics: naive rules use the spike threshold on today's
    ratio; balanced probabilistic models use ``baselines.cv_threshold``."""
    return naive_threshold_score(cfg) if not model.probabilistic else cfg.baselines.cv_threshold


# ------------------------------------------------------------------ evaluation helpers


def score_rows(
    model: Model, rows: pd.DataFrame, pred: np.ndarray, cfg: Config, threshold: float | None = None
) -> dict[str, float]:
    """Metrics for one model on ``rows`` (already labelled for its task)."""
    if model.task == "clf":
        thr = cv_decision_threshold(model, cfg) if threshold is None else threshold
        return classification_metrics(rows["y_spike"], pred, pred >= thr, model.probabilistic)
    return regression_metrics(
        rows["y_ratio"], pred, rows["m_t"], rows["p_t"], rows["r_lag_0"].fillna(0)
    )


def cross_validate(model: Model, df: pd.DataFrame, cfg: Config) -> list[dict]:
    """Fit a fresh copy per fold on fold-train rows, score on fold-validation rows."""
    data = labelled(df, model.task)
    out = []
    for fold in walk_forward_folds(data, cfg):
        tr, va = data.loc[fold.train_idx], data.loc[fold.val_idx]
        m = copy.deepcopy(model).fit(tr, target(tr, model.task))
        out.append({"fold": fold.k, **score_rows(m, va, m.predict(va), cfg)})
    return out


def _key(model: Model) -> str:
    return json.dumps(model.params(), sort_keys=True, default=str)


def run_cv(models: list[Model], df: pd.DataFrame, cfg: Config, family: str) -> pd.DataFrame:
    rows = []
    for model in models:
        t0 = time.time()
        folds = cross_validate(model, df, cfg)
        res = pd.DataFrame(folds).assign(
            model=model.name, task=model.task, params=_key(model), family=family
        )
        rows.append(res)
        mean = res.drop(columns=["fold", "model", "task", "params", "family"]).mean()
        key = CLF_KEY if model.task == "clf" else REG_KEY
        print(
            f"[cv] {model.task} {model.name:18s} {_key(model):60s} {key}={mean[key]:.4f} "
            f"({time.time() - t0:.0f}s)"
        )
        with tracking.run(
            cfg,
            cfg.mlflow.experiment_cv,
            f"{model.task}-{model.name}",
            params=model.params(),
            tags={"task": model.task, "family": family},
        ) as ml:
            ml.log_metrics({f"cv_{k}": float(v) for k, v in mean.items() if np.isfinite(v)})
            for fr in folds:
                ml.log_metrics(
                    {
                        f"fold_{k}": float(v)
                        for k, v in fr.items()
                        if k != "fold" and np.isfinite(v)
                    },
                    step=fr["fold"],
                )
    return pd.concat(rows, ignore_index=True)


def summarise(results: pd.DataFrame, task: str) -> pd.DataFrame:
    """Best hyperparameter variant per model (by CV mean), mean +/- std over folds."""
    r = results[results["task"] == task]
    key = CLF_KEY if task == "clf" else REG_KEY
    metric_cols = [c for c in r.columns if c not in ("fold", "model", "task", "params", "family")]
    agg = r.groupby(["model", "params"])[metric_cols].agg(["mean", "std"])
    best = []
    for _model, g in agg.groupby(level="model"):
        g = g.sort_values((key, "mean"), ascending=(task == "reg"))
        best.append(g.iloc[[0]])
    agg = pd.concat(best).sort_values((key, "mean"), ascending=(task == "reg"))
    return agg


def to_markdown(agg: pd.DataFrame, task: str) -> str:
    cols = (
        ["pr_auc", "roc_auc", "f1", "f2", "precision", "recall", "mcc", "brier", "ece"]
        if task == "clf"
        else ["mae_ratio", "rmse_ratio", "mase", "mae_rs", "mape", "r2", "directional_accuracy"]
    )
    shown = (
        "C",
        "alpha",
        "max_depth",
        "interactions",
        "learning_rate",
        "min_samples_leaf",
        "max_bins",
        "use_sample_weight",
        "n_features",
    )
    rows = []
    for (model, params), r in agg.iterrows():
        p = json.loads(params)
        compact = ", ".join(f"{k}={p[k]}" for k in shown if k in p and p[k] not in ("", None))
        row = {"model": model, "params": compact or "-"}
        for c in cols:
            if (c, "mean") in r.index and np.isfinite(r[(c, "mean")]):
                row[c] = f"{r[(c, 'mean')]:.3f} ± {r[(c, 'std')]:.3f}"
            else:
                row[c] = "-"
        rows.append(row)
    return pd.DataFrame(rows).to_markdown(index=False)


def write_cv_tables(results: pd.DataFrame, cfg: Config, folds_md: str) -> None:
    out = cfg.path("reports/tables")
    out.mkdir(parents=True, exist_ok=True)
    for task, name, title in [
        ("clf", "cv_classification", "Spike warning (classification)"),
        ("reg", "cv_regression", "Price ratio forecast (regression)"),
    ]:
        agg = summarise(results, task)
        flat = agg.copy()
        flat.columns = [f"{a}_{b}" for a, b in flat.columns]
        flat.reset_index().to_csv(out / f"{name}.csv", index=False)
        text = [
            f"# Walk-forward CV - {title}",
            "",
            f"{cfg.cv.n_folds} expanding-window folds on Train, {cfg.cv.fold_months}-month "
            f"validation windows, embargo {cfg.cv.embargo} trading days. Mean ± std over "
            "folds; best hyperparameters per model.",
            "",
            "Folds:",
            "",
            folds_md,
            "",
            to_markdown(agg, task),
            "",
        ]
        (out / f"{name}.md").write_text("\n".join(text), encoding="utf-8")


# ------------------------------------------------------------------ CV stage


def ebm_grid(cfg: Config, task: str, features: list[str]) -> list[EBM]:
    g = cfg.ebm.tune_grid
    combos = [dict(zip(g, vals, strict=True)) for vals in itertools.product(*g.values())]
    return [
        EBM(
            task,
            features,
            ebm_params(cfg, outer_bags=cfg.ebm.tune_outer_bags, **c),
            cfg.seed,
            use_sample_weight=cfg.ebm.use_sample_weight,
            monotone=cfg.ebm.monotone_clf if task == "clf" else None,
        )
        for c in combos
    ]


def best_params(results: pd.DataFrame, model: str, task: str) -> dict:
    r = results[(results["model"] == model) & (results["task"] == task)]
    key = CLF_KEY if task == "clf" else REG_KEY
    means = r.groupby("params")[key].mean()
    best = means.idxmin() if task == "reg" else means.idxmax()
    return json.loads(best)


def run_cv_stage(
    cfg: Config, df: pd.DataFrame, include_baselines: bool = True, ebm_name: str = "ebm"
) -> pd.DataFrame:
    feats = model_features(cfg)
    parts = []
    path = cfg.path("reports/cv_results.csv")
    if include_baselines:
        parts.append(run_cv(baseline_grid(cfg, feature_columns(cfg)), df, cfg, "baseline"))
    elif path.exists():
        prev = pd.read_csv(path)
        parts.append(prev[prev["model"] != ebm_name])
    for task in ("clf", "reg"):
        grid = ebm_grid(cfg, task, feats)
        for m in grid:
            m.name = ebm_name
        parts.append(run_cv(grid, df, cfg, "ebm"))
    # Class weighting: compare best EBM classifier with vs without sample weights.
    res = pd.concat(parts, ignore_index=True)
    bp = best_params(res, ebm_name, "clf")
    hp = {k: bp[k] for k in ("interactions", "learning_rate", "min_samples_leaf")}
    alt = EBM(
        "clf",
        feats,
        ebm_params(cfg, outer_bags=cfg.ebm.tune_outer_bags, **hp),
        cfg.seed,
        use_sample_weight=not cfg.ebm.use_sample_weight,
        monotone=cfg.ebm.monotone_clf,
        name=ebm_name,
    )
    res = pd.concat([res, run_cv([alt], df, cfg, "ebm")], ignore_index=True)
    res.to_csv(path, index=False)
    folds_md = describe_folds(
        walk_forward_folds(labelled(df, "clf"), cfg), labelled(df, "clf")
    ).to_markdown(index=False)
    write_cv_tables(res, cfg, folds_md)
    return res


# ------------------------------------------------------------------ final stage


def final_models(cfg: Config, results: pd.DataFrame) -> list[Model]:
    """One model per (family, task) with its best CV hyperparameters, at full strength."""
    feats_all, feats = feature_columns(cfg), model_features(cfg)
    grid = baseline_grid(cfg, feats_all)
    chosen: list[Model] = []
    for task in ("clf", "reg"):
        for name in sorted({m.name for m in grid if m.task == task}):
            if name in NAIVE:
                chosen.append(Persistence(task) if name == NAIVE[0] else SeasonalNaive(task))
                continue
            bp = best_params(results, name, task)
            for m in grid:
                if m.task == task and m.name == name and _key(m) == json.dumps(bp, sort_keys=True):
                    chosen.append(m)
                    break
        bp = best_params(results, "ebm", task)
        hp = {k: bp[k] for k in ("interactions", "learning_rate", "min_samples_leaf")}
        use_w = bool(bp.get("use_sample_weight", False)) if task == "clf" else False
        chosen.append(
            EBM(
                task,
                feats,
                ebm_params(cfg, **hp),
                cfg.seed,
                use_sample_weight=use_w,
                monotone=cfg.ebm.monotone_clf if task == "clf" else None,
            )
        )
    return chosen


def oof_scores(model: Model, df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Out-of-fold scores from the walk-forward folds (fresh model copy per fold)."""
    data = labelled(df, model.task)
    parts = []
    for fold in walk_forward_folds(data, cfg):
        tr, va = data.loc[fold.train_idx], data.loc[fold.val_idx]
        m = copy.deepcopy(model).fit(tr, target(tr, model.task))
        parts.append(pd.DataFrame({"y": va["y_spike"].astype(int), "score": m.predict(va)}))
    return pd.concat(parts)


def choose_threshold(model: Model, df: pd.DataFrame, cfg: Config) -> dict:
    """Decision threshold = max F1 on pooled walk-forward out-of-fold predictions (Train).

    The Calibration block (Jun-Nov 2025) is unusually calm (6.8% spikes, ~46 positives), so a
    threshold tuned there is noisy and too low; the 5 CV folds span ~3 years and ~700 spikes.
    The Calibration-optimal threshold is still computed and reported as a sensitivity check.
    """
    if not model.probabilistic:
        return {"threshold": naive_threshold_score(cfg), "rule": "ratio > spike_threshold"}
    oof = oof_scores(model, df, cfg)
    t, f1 = best_f1_threshold(oof["y"], oof["score"])
    return {
        "threshold": t,
        "rule": "max F1 on walk-forward out-of-fold predictions (Train)",
        "oof_f1": f1,
        "threshold_precision_0.6": precision_threshold(oof["y"], oof["score"], 0.6),
    }


def run_final_stage(cfg: Config, df: pd.DataFrame, results: pd.DataFrame) -> dict:
    models_dir = cfg.path("models")
    (models_dir / "baselines").mkdir(parents=True, exist_ok=True)
    meta: dict = {"models": {}}
    for model in final_models(cfg, results):
        tr = labelled(df[df["split"] == "train"], model.task)
        cal = labelled(df[df["split"] == "calib"], model.task)
        thr = choose_threshold(model, df, cfg) if model.task == "clf" else {}  # before fitting
        t0 = time.time()
        model.fit(tr, target(tr, model.task))
        entry = {
            "task": model.task,
            "params": model.params(),
            "train_rows": len(tr),
            "fit_seconds": round(time.time() - t0, 1),
        }
        if model.task == "clf":
            entry |= thr
            cal_score = model.predict(cal)
            entry["threshold_calib_sensitivity"] = best_f1_threshold(cal["y_spike"], cal_score)[0]
            entry["calib"] = score_rows(model, cal, cal_score, cfg, entry["threshold"])
        else:
            entry["calib"] = score_rows(model, cal, model.predict(cal), cfg)
        fname = (
            f"ebm_{model.task}.pkl"
            if isinstance(model, EBM)
            else f"baselines/{model.name}_{model.task}.pkl"
        )
        save(model, models_dir / fname)
        entry["artifact"] = f"models/{fname}"
        key = model.name if not isinstance(model, EBM) else "ebm"
        meta["models"][f"{key}_{model.task}"] = entry
        print(f"[final] {model.task} {model.name:18s} fitted in {entry['fit_seconds']}s")

    # Conformal intervals around the EBM regressor, calibrated on the Calibration block.
    from src.models.ebm import load

    reg = load(models_dir / "ebm_reg.pkl")
    cal = labelled(df[df["split"] == "calib"], "reg")
    conf = conformal.fit_split_conformal(reg, cal, cfg.conformal.alphas)
    conformal.save(conf, models_dir / "conformal.pkl")
    meta["conformal"] = conformal.summary(conf, reg, cal, cfg)

    # Frozen feature rows for serving (API/UI answer from these; no runtime feature building).
    keep = ["date", "item", "split", "p_t", "m_t", "p_future", "y_spike", "y_ratio", "post_ditwah"]
    cols = keep + [c for c in feature_columns(cfg) if c not in keep]
    df[cols].to_parquet(models_dir / "serving_features.parquet", index=False)
    return meta


def write_metadata(cfg: Config, meta: dict) -> Path:
    import importlib.metadata as im

    libs = [
        "interpret",
        "scikit-learn",
        "mapie",
        "pandas",
        "numpy",
        "mlflow",
        "evidently",
        "shap",
        "fastapi",
        "streamlit",
    ]
    meta |= {
        "model_version": cfg.model_version,
        "git_commit": tracking.git_commit(),
        "data_sha256": tracking.data_sha256(cfg),
        "train_period": [str(cfg.splits.train_start), str(cfg.splits.train_end)],
        "calib_period": [str(cfg.splits.calib_start), str(cfg.splits.calib_end)],
        "test_period": [str(cfg.splits.test_start), str(cfg.splits.test_end)],
        "horizon": cfg.targets.horizon,
        "spike_threshold": cfg.targets.spike_threshold,
        "items": cfg.data.items,
        "features": model_features(cfg),
        "library_versions": {lib: im.version(lib) for lib in libs},
        "config": cfg.model_dump(mode="json"),
    }
    out = cfg.path("models/metadata.json")
    out.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out


def run(cfg: Config, stages: tuple[str, ...] = ("cv", "final")) -> None:
    """Pipeline step ``train``."""
    df = load_frame(cfg)
    if "cv" in stages:
        results = run_cv_stage(cfg, df)
    else:
        results = pd.read_csv(cfg.path("reports/cv_results.csv"))
    if "final" in stages:
        meta = run_final_stage(cfg, df, results)
        meta["tuning"] = {t: best_params(results, "ebm", t) for t in ("clf", "reg")}
        path = write_metadata(cfg, meta)
        with tracking.run(
            cfg,
            cfg.mlflow.experiment_final,
            f"final-{cfg.model_version}",
            params={"model_version": cfg.model_version},
        ) as ml:
            for key, entry in meta["models"].items():
                ml.log_metrics(
                    {
                        f"calib_{key}_{k}": v
                        for k, v in entry["calib"].items()
                        if isinstance(v, float) and np.isfinite(v)
                    }
                )
            ml.log_artifact(str(path))
            register_models(cfg, ml)
        print(f"[train] metadata -> {path}")


def register_models(cfg: Config, ml) -> None:
    """Log the final EBMs to the MLflow model registry and point the 'production' alias at them.

    (MLflow 2.9+ replaced fixed 'stages' with free-form aliases; 'production' plays that role.)
    """
    from mlflow import MlflowClient

    from src.models.ebm import load

    client = MlflowClient()
    for task in ("clf", "reg"):
        name = f"veg_spike_ebm_{task}"
        try:
            model = load(cfg.path(f"models/ebm_{task}.pkl"))
            cls = type(model.model)
            # MLflow 3 saves sklearn models with skops (safe format): declare the EBM class trusted.
            info = ml.sklearn.log_model(
                model.model,
                name=f"ebm_{task}",
                registered_model_name=name,
                skops_trusted_types=[f"{cls.__module__}.{cls.__qualname__}"],
            )
            version = info.registered_model_version
            client.set_registered_model_alias(name, "production", version)
            client.set_model_version_tag(name, version, "model_version", cfg.model_version)
            print(f"[train] registered {name} v{version} @production")
        except Exception as exc:  # registry problems must never fail training
            print(f"[train] model registry skipped for {name}: {exc!r}")
