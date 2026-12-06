"""Data endpoints for the web dashboard (``/api/*``) and the static front end.

Everything is answered from frozen artifacts (models/, reports/); nothing is fetched at runtime.
Responses are plain JSON shaped for the charts, so the browser does no modelling.
"""

from __future__ import annotations

import json
import math
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse

from src.api.deps import ready_predictor
from src.config import ROOT
from src.evaluation.metrics import event_metrics
from src.features.labels import (
    FEATURES,
    SINHALA,
    feature_kind,
    feature_label,
    model_label,
    term_label,
)
from src.serving import PredictionError, Predictor

router = APIRouter(prefix="/api", tags=["dashboard"])

EDITABLE = [
    "r_lag_0",
    "ret_5",
    "vol_20",
    "max_ratio_20",
    "retail_margin",
    "spread_pettah",
    "basket_ratio",
    "days_since_last_spike",
]


# ------------------------------------------------------------------ helpers


def clean(obj):
    """Make anything JSON-safe: numpy -> python, NaN/inf -> None, Timestamp -> 'YYYY-MM-DD'."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [clean(v) for v in obj]
    if isinstance(obj, (pd.Series, pd.Index)):
        return clean(obj.tolist())
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is pd.NaT:
        return None
    return obj


def respond(obj) -> JSONResponse:
    return JSONResponse(clean(obj))


def _guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except PredictionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _read_json(rel: str):
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _read_csv(rel: str) -> pd.DataFrame | None:
    p = ROOT / rel
    return pd.read_csv(p) if p.exists() else None


def _item_rows(p: Predictor, item: str) -> pd.DataFrame:
    return p.features[p.features["item"] == item].sort_values("date").reset_index(drop=True)


def target_date(p: Predictor, item: str, when: str) -> tuple[str, bool]:
    """Date h trading days after ``when`` (the day the forecast is about) and whether estimated."""
    rows = _item_rows(p, item)
    pos = rows.index[rows["date"] == pd.Timestamp(when)]
    h = p.cfg.targets.horizon
    if len(pos) and pos[0] + h < len(rows):
        return rows.loc[pos[0] + h, "date"].strftime("%Y-%m-%d"), False
    return (pd.Timestamp(when) + pd.Timedelta(days=7)).strftime("%Y-%m-%d"), True


def drivers(expl: dict, top: int = 10) -> list[dict]:
    out = []
    for c in expl["contributions"][:top]:
        feats = c["term"].split(" & ")
        out.append(
            {
                "term": c["term"],
                "label": term_label(c["term"]),
                "value": c["value"],
                "contribution": c["contribution"],
                "kind": feature_kind(feats[0]) if len(feats) == 1 else "pair",
                "feature": feats[0] if len(feats) == 1 else None,
                "parts": [feature_kind(f) for f in feats],
            }
        )
    return out


def _sentence_reasons(expl: dict, n: int = 3) -> list[dict]:
    ups = [c for c in expl["contributions"] if c["contribution"] > 0][:n]
    return [
        {
            "label": term_label(c["term"]),
            "value": c["value"],
            "contribution": c["contribution"],
            "feature": c["term"] if " & " not in c["term"] else None,
            "kind": feature_kind(c["term"]) if " & " not in c["term"] else "pair",
            "parts": [feature_kind(f) for f in c["term"].split(" & ")],
        }
        for c in ups
    ]


# ------------------------------------------------------------------ context + overview


@router.get("/context")
def context(p: Predictor = Depends(ready_predictor)):
    f = p.features
    usable = f[f["m_t"].notna()]
    test = usable[usable["split"] == "test"]
    return respond(
        {
            "items": [{"name": i, "sinhala": SINHALA.get(i, "")} for i in p.items],
            "test_dates": sorted(test["date"].dt.strftime("%Y-%m-%d").unique()),
            "all_dates": sorted(usable["date"].dt.strftime("%Y-%m-%d").unique()),
            "date_range": [usable["date"].min(), usable["date"].max()],
            "latest_date": usable["date"].max(),
            "model_version": p.meta.get("model_version"),
            "git_commit": p.meta.get("git_commit"),
            "data_sha256": p.meta.get("data_sha256"),
            "horizon": p.cfg.targets.horizon,
            "spike_ratio": p.cfg.targets.spike_threshold,
            "baseline_window": p.cfg.targets.baseline_window,
            "decision_threshold": p.threshold,
            "risk_bands": {"low": p.cfg.ui.risk_bands.low, "high": p.cfg.ui.risk_bands.high},
            "periods": {k: p.meta.get(k) for k in ("train_period", "calib_period", "test_period")},
            "ditwah": list(p.cfg.features.ditwah_window),
            "feature_labels": {k: {"label": v[0], "kind": v[1]} for k, v in FEATURES.items()},
        }
    )


@router.get("/outlook")
def outlook(date: date = Query(...), p: Predictor = Depends(ready_predictor)):
    """The market board: one row per vegetable for a decision date."""
    rows = []
    for item in p.items:
        try:
            pr = p.predict(item, date)
            ex = p.explain(item, date, "spike")
        except PredictionError:
            continue
        m = pr["median_ref"]
        rows.append(
            pr
            | {
                "sinhala": SINHALA.get(item, ""),
                "ratio_today": pr["price_today"] / m,
                "ratio_forecast": pr["price_forecast"] / m,
                "ratio_lo80": pr["interval_80"][0] / m,
                "ratio_hi80": pr["interval_80"][1] / m,
                "ratio_lo90": pr["interval_90"][0] / m,
                "ratio_hi90": pr["interval_90"][1] / m,
                "reasons": _sentence_reasons(ex),
            }
        )
    if not rows:
        raise HTTPException(422, f"no predictions available for {date}")
    rows.sort(key=lambda r: -r["spike_probability"])
    td, est = target_date(p, rows[0]["item"], str(date))
    return respond({"date": str(date), "target_date": td, "target_estimated": est, "rows": rows})


@router.get("/item")
def item_detail(
    item: str = Query(...),
    date: date = Query(...),
    n: int = 90,
    p: Predictor = Depends(ready_predictor),
):
    pr = _guard(p.predict, item, date)
    ex = _guard(p.explain, item, date, "spike")
    exr = _guard(p.explain, item, date, "price")
    hist = p.history(item, date, n)
    td, est = target_date(p, item, str(date))
    return respond(
        pr
        | {
            "sinhala": SINHALA.get(item, ""),
            "target_date": td,
            "target_estimated": est,
            "history": {
                "date": hist["date"],
                "price": hist["p_t"],
                "median": hist["m_t"],
            },
            "drivers": drivers(ex, 10),
            "reasons": _sentence_reasons(ex),
            "intercept": ex["intercept"],
            "raw_score": ex["raw_score"],
            "price_drivers": drivers(exr, 8),
        }
    )


@router.get("/features")
def editable_features(
    item: str = Query(...), date: date = Query(...), p: Predictor = Depends(ready_predictor)
):
    """Inputs the what-if sliders may change, with current value and a sensible range."""
    r = _guard(p.row, item, date).iloc[0]
    train = p.features[p.features["split"] == "train"]
    out = []
    for name in EDITABLE:
        if name not in p.clf.features:
            continue
        lo, hi = (float(train[name].quantile(q)) for q in (0.02, 0.98))
        kind = feature_kind(name)
        cur = float(r[name]) if pd.notna(r[name]) else 0.0
        step = 1.0 if kind == "days" else 0.01
        out.append(
            {
                "name": name,
                "label": feature_label(name),
                "kind": kind,
                "current": cur,
                "min": min(lo, cur),
                "max": max(hi, cur),
                "step": step,
            }
        )
    return respond(out)


# ------------------------------------------------------------------ track record (test replay)


@router.get("/timeline")
def timeline(p: Predictor = Depends(ready_predictor)):
    path = ROOT / "reports/predictions_test.parquet"
    if not path.exists():
        raise HTTPException(404, "run `make evaluate` first")
    d = pd.read_parquet(path).sort_values(["item", "date"])
    h = p.cfg.targets.horizon
    items, summary = {}, {}
    for item, g in d.groupby("item"):
        g = g.reset_index(drop=True)
        lab = g[g["y_spike"].notna()]
        flag = lab["spike_flag"].astype(int)
        y = lab["y_spike"].astype(int)
        ev = event_metrics(lab.assign(pred=flag)[["date", "item", "y_spike", "pred"]], h)
        inside80 = (lab["p_future"] >= lab["lo_80"]) & (lab["p_future"] <= lab["hi_80"])
        items[item] = {
            "date": g["date"],
            "label_date": g["label_date"],
            "price_today": g["p_t"],
            "median": g["m_t"],
            "actual": g["p_future"],
            "forecast": g["price_forecast"],
            "lo80": g["lo_80"],
            "hi80": g["hi_80"],
            "lo90": g["lo_90"],
            "hi90": g["hi_90"],
            "prob": g["spike_probability"],
            "flag": g["spike_flag"],
            "spike": g["y_spike"],
        }
        summary[item] = {
            "rows": len(lab),
            "spikes": int(y.sum()),
            "warnings": int(flag.sum()),
            "caught": int(((flag == 1) & (y == 1)).sum()),
            "false_alarms": int(((flag == 1) & (y == 0)).sum()),
            "precision": float(((flag == 1) & (y == 1)).sum() / max(flag.sum(), 1)),
            "recall": float(((flag == 1) & (y == 1)).sum() / max(y.sum(), 1)),
            "events": ev["n_events"],
            "event_recall": ev["event_recall"],
            "coverage80": float(inside80.mean()),
        }
    return respond(
        {
            "items": items,
            "summary": summary,
            "threshold": p.threshold,
            "ditwah": list(p.cfg.features.ditwah_window),
            "spike_ratio": p.cfg.targets.spike_threshold,
        }
    )


# ------------------------------------------------------------------ insights


@lru_cache(maxsize=1)
def _insights_static():
    seasonal = _read_csv("reports/xai/seasonal_profile.csv")
    seas = None
    if seasonal is not None:
        seasonal = seasonal.set_index("item")
        seas = {
            "items": list(seasonal.index),
            "months": [int(c) for c in seasonal.columns],
            "values": seasonal.to_numpy().tolist(),
        }
    comp = _read_csv("reports/xai/ebm_vs_shap_importance.csv")
    comparison = None
    if comp is not None:
        comp = comp.rename(columns={comp.columns[0]: "feature"}).fillna(0)
        comp["ebm_share"] = comp["ebm"] / comp["ebm"].sum()
        comp["shap_share"] = comp["shap_rf"] / comp["shap_rf"].sum()
        comp["label"] = comp["feature"].map(feature_label)
        comparison = comp.sort_values("ebm_share", ascending=False).head(14).to_dict("records")
    return {
        "seasonal": seas,
        "ebm_vs_shap": comparison,
        "ebm_vs_shap_stats": _read_json("reports/xai/ebm_vs_shap.json"),
        "improvement": _read_json("reports/xai/improvement_steps.json"),
    }


@router.get("/insights")
def insights(task: str = Query("clf", pattern="^(clf|reg)$")):
    imp = _read_csv(f"reports/xai/importance_{task}.csv")
    if imp is None:
        raise HTTPException(404, "run `make explain` first")
    imp["label"] = imp["term"].map(term_label)
    shapes = sorted(
        {
            pth.stem.replace(f"shape_{task}_", "")
            for pth in (ROOT / "reports/xai").glob(f"shape_{task}_*.csv")
        }
    )
    figs = sorted(
        pth.name for pth in (ROOT / "reports/figures").glob(f"xai_interaction_{task}_*.png")
    )
    return respond(
        {
            "task": task,
            "importance": imp.to_dict("records"),
            "shape_terms": [{"term": t, "label": feature_label(t)} for t in shapes],
            "interaction_figures": figs,
        }
        | _insights_static()
    )


@router.get("/shape")
def shape(task: str = Query("clf", pattern="^(clf|reg)$"), term: str = Query(...)):
    if "/" in term or ".." in term:
        raise HTTPException(422, "invalid term")
    tab = _read_csv(f"reports/xai/shape_{task}_{term}.csv")
    if tab is None:
        raise HTTPException(404, f"no shape function for '{term}'")
    categorical = "x_left" not in tab.columns
    return respond(
        {
            "term": term,
            "label": feature_label(term),
            "kind": feature_kind(term),
            "categorical": categorical,
            "x": tab["x"].tolist(),
            "x_left": [] if categorical else tab["x_left"].tolist(),
            "x_right": [] if categorical else tab["x_right"].tolist(),
            "score": tab["score"].tolist(),
            "lower": tab["lower"].tolist(),
            "upper": tab["upper"].tolist(),
        }
    )


# ------------------------------------------------------------------ performance + monitoring


@router.get("/performance")
def performance():
    m = _read_json("reports/metrics.json")
    if m is None:
        raise HTTPException(404, "run `make evaluate` first")
    for block in ("classification", "regression"):
        for key, v in m[block].items():
            v["label"] = model_label(key)
    curves = _read_json("reports/curves.json")
    cvc, cvr = (
        _read_csv("reports/tables/cv_classification.csv"),
        _read_csv("reports/tables/cv_regression.csv"),
    )
    return respond(
        {
            "classification": m["classification"],
            "regression": m["regression"],
            "conformal": m["conformal"],
            "bootstrap": m["bootstrap"],
            "slices": m["slices"],
            "per_item": m["per_item"],
            "gate": m["gate"],
            "model_version": m.get("model_version"),
            "curves": curves,
            "cv_classification": []
            if cvc is None
            else cvc.assign(label=cvc["model"].map(model_label)).to_dict("records"),
            "cv_regression": []
            if cvr is None
            else cvr.assign(label=cvr["model"].map(model_label)).to_dict("records"),
        }
    )


def _rolling_coverage(d: pd.DataFrame, lo: str, hi: str, window: int = 20) -> pd.Series:
    lab = d[d["p_future"].notna() & d[lo].notna()]
    inside = ((lab["p_future"] >= lab[lo]) & (lab["p_future"] <= lab[hi])).astype(float)
    return inside.groupby(lab["date"]).mean().rolling(window, min_periods=5).mean()


@router.get("/monitoring")
def monitoring(p: Predictor = Depends(ready_predictor)):
    drift = _read_json("reports/drift_summary.json")
    policy = _read_csv("reports/tables/retraining_policy.csv")
    m = _read_json("reports/metrics.json") or {}
    pred_path = ROOT / "reports/predictions_test.parquet"
    cov = None
    if pred_path.exists():
        d = pd.read_parquet(pred_path)
        s, a = (
            _rolling_coverage(d, "lo_80", "hi_80"),
            _rolling_coverage(d, "lo_80_aci", "hi_80_aci"),
        )
        cov = {"date": s.index, "static": s.to_numpy(), "adaptive": a.reindex(s.index).to_numpy()}
    return respond(
        {
            "drift": drift,
            "policy": [] if policy is None else policy.to_dict("records"),
            "gate": m.get("gate"),
            "conformal": m.get("conformal"),
            "rolling_coverage": cov,
            "has_report": (ROOT / "reports/drift.html").exists(),
            "thresholds": {
                "drift_quantile": p.cfg.monitoring.drift_quantile,
                "coverage_drop": p.cfg.monitoring.coverage_drop,
                "pr_auc_margin": p.cfg.monitoring.pr_auc_margin,
            },
        }
    )


@router.get("/seasonal")
def seasonal():
    """Seasonal outlook for next year (built by `make explain` / `python -m src.seasonal`)."""
    d = _read_json("reports/seasonal_outlook.json")
    if d is None:
        raise HTTPException(404, "run `make explain` (or `python -m src.seasonal`) first")
    return respond(d)


@router.get("/about")
def about(p: Predictor = Depends(ready_predictor)):
    card = ROOT / "reports/model_card.md"
    dec = ROOT / "reports/DECISIONS.md"
    meta = p.meta
    return respond(
        {
            "model_card": card.read_text(encoding="utf-8") if card.exists() else "",
            "decisions": dec.read_text(encoding="utf-8") if dec.exists() else "",
            "meta": {
                "model_version": meta.get("model_version"),
                "git_commit": meta.get("git_commit"),
                "data_sha256": meta.get("data_sha256"),
                "items": meta.get("items"),
                "train_period": meta.get("train_period"),
                "calib_period": meta.get("calib_period"),
                "test_period": meta.get("test_period"),
                "libraries": meta.get("library_versions"),
                "n_features": len(meta.get("features", [])),
            },
        }
    )


def static_dir() -> Path:
    return Path(__file__).resolve().parent / "static"
