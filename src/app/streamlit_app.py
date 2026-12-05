"""Streamlit UI (task T11, docs/08). Run: ``make app`` -> http://localhost:8501

Six pages: Forecast, Why?, What-if, Model insights, Performance, About.
Reads frozen artifacts only (models/, reports/); never calls an external API.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # allow `streamlit run src/app/streamlit_app.py` from anywhere
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.serving import PredictionError, Predictor  # noqa: E402

REPO_URL = "https://github.com/vihangasath/vegetableML"
BLUE, ORANGE, GREEN, GREY, RED = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#999999",
    "#D55E00",
)  # colour-blind safe
BAND_COLOURS = {"Low": GREEN, "Medium": ORANGE, "High": RED}

st.set_page_config(page_title="Veg price spike early warning", page_icon="🥬", layout="wide")


@st.cache_resource
def predictor() -> Predictor:
    return Predictor()


@st.cache_data
def predictions() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "reports/predictions_test.parquet")


@st.cache_data
def read_text(rel: str) -> str:
    p = ROOT / rel
    return p.read_text() if p.exists() else ""


def pct(x: float) -> str:
    return f"{x:.0%}"


def rs(x: float) -> str:
    return f"Rs. {x:,.0f}/kg"


# ------------------------------------------------------------------ sidebar

P = predictor()
meta = P.meta
st.sidebar.title("🥬 Spike early warning")
st.sidebar.caption("Dambulla wholesale market, Sri Lanka - 1 week ahead")
item = st.sidebar.selectbox(
    "Vegetable", P.items, index=P.items.index("Beans") if "Beans" in P.items else 0
)
any_date = st.sidebar.toggle("Allow any date (not only Test period)", value=False)
dates = P.dates(item)
if not any_date:
    t0, t1 = (pd.Timestamp(x).date() for x in meta["test_period"])
    dates = [d for d in dates if t0 <= d <= t1]
default = next((d for d in dates if str(d) == "2025-12-01"), dates[len(dates) // 3])
day = st.sidebar.selectbox(
    "Decision date (YYYY-MM-DD)",
    dates,
    index=dates.index(default),
    format_func=lambda d: d.strftime("%Y-%m-%d"),
)
page = st.sidebar.radio(
    "Page", ["Forecast", "Why?", "What-if", "Model insights", "Performance", "About"]
)
st.sidebar.divider()
st.sidebar.caption(
    f"Model **{meta['model_version']}** · commit `{meta['git_commit'][:7]}` · "
    f"decision threshold {P.threshold:.2f}"
)
st.sidebar.markdown(f"[GitHub repository]({REPO_URL})")

try:
    pred = P.predict(item, day)
except PredictionError as exc:
    st.error(str(exc))
    st.stop()


# ------------------------------------------------------------------ pages


def page_forecast():
    st.header(f"{item} - forecast for ~1 week after {day:%Y-%m-%d}")
    band = pred["risk_band"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Price today", rs(pred["price_today"]))
    c2.metric(
        "Forecast in ~1 week",
        rs(pred["price_forecast"]),
        f"{pred['price_forecast'] / pred['price_today'] - 1:+.0%} vs today",
    )
    lo, hi = pred["interval_80"]
    c3.metric("80% interval", f"{lo:,.0f} – {hi:,.0f}")
    c4.metric("Spike risk", pct(pred["spike_probability"]), band, delta_color="off")
    st.markdown(
        f"<span style='background:{BAND_COLOURS[band]};color:white;padding:4px 10px;border-radius:6px'>"
        f"{band} risk</span> &nbsp; Warning issued when probability ≥ {pct(P.threshold)} "
        f"(frozen on the Calibration period). Spike = price > {P.cfg.targets.spike_threshold:.2f} × "
        f"4-week median = {rs(pred['spike_line'])}.",
        unsafe_allow_html=True,
    )

    hist = P.history(item, day, 60)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=hist["date"], y=hist["p_t"], name="Actual price", line=dict(color="black"))
    )
    fig.add_trace(
        go.Scatter(
            x=hist["date"], y=hist["m_t"], name="4-week median", line=dict(color=GREY, dash="dot")
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hist["date"],
            y=hist["m_t"] * P.cfg.targets.spike_threshold,
            name="Spike line",
            line=dict(color=RED, dash="dash"),
        )
    )
    pt = predictions()
    row = pt[(pt["item"] == item) & (pt["date"] == pd.Timestamp(day))]
    target_date = (
        row["label_date"].iloc[0]
        if len(row) and pd.notna(row["label_date"].iloc[0])
        else (pd.Timestamp(day) + pd.Timedelta(days=7))
    )
    for lvl, colour, op in [(90, "#56B4E9", 0.25), (80, BLUE, 0.35)]:
        lo, hi = pred[f"interval_{lvl}"]
        fig.add_trace(
            go.Scatter(
                x=[target_date, target_date],
                y=[lo, hi],
                mode="lines",
                line=dict(color=colour, width=14),
                opacity=op,
                name=f"{lvl}% interval",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[target_date],
            y=[pred["price_forecast"]],
            mode="markers",
            marker=dict(color=BLUE, size=11, symbol="diamond"),
            name="Forecast",
        )
    )
    if pred["actual_future_price"] is not None:
        fig.add_trace(
            go.Scatter(
                x=[target_date],
                y=[pred["actual_future_price"]],
                mode="markers",
                marker=dict(color=ORANGE, size=11, symbol="x"),
                name="Actual (known later)",
            )
        )
    fig.update_layout(
        title=f"{item}: last 60 trading days and 1-week-ahead forecast",
        yaxis_title="Price (Rs./kg)",
        xaxis_title="Date",
        height=430,
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, use_container_width=True)

    e = P.explain(item, day, "spike")
    up = [c for c in e["contributions"] if c["contribution"] > 0][:3]
    down = [c for c in e["contributions"] if c["contribution"] < 0][:2]
    reasons = ", ".join(f"**{c['term']}** = {c['value']}" for c in up) or "no strong upward drivers"
    st.info(
        f"**{band} risk ({pct(pred['spike_probability'])}).** Main factors pushing risk up: {reasons}."
        + (f" Pulling it down: {', '.join(c['term'] for c in down)}." if down else "")
        + " See *Why?* for the full breakdown."
    )


def page_why():
    st.header(f"Why? - {item}, {day:%Y-%m-%d}")
    target = st.radio(
        "Explain",
        ["spike", "price"],
        horizontal=True,
        format_func=lambda t: (
            "Spike risk (classifier)" if t == "spike" else "Price ratio (regressor)"
        ),
    )
    e = P.explain(item, day, target)
    top = pd.DataFrame(e["contributions"]).head(15)
    unit = "log-odds" if target == "spike" else "log price ratio"
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            y=["intercept"] + top["term"].tolist() + ["final"],
            x=[e["intercept"]] + top["contribution"].tolist() + [None],
            measure=["absolute"] + ["relative"] * len(top) + ["total"],
            increasing=dict(marker=dict(color=RED)),
            decreasing=dict(marker=dict(color=BLUE)),
            totals=dict(marker=dict(color=GREY)),
        )
    )
    fig.update_layout(
        title=f"Exact term contributions ({unit}), top 15 by size",
        height=560,
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig, use_container_width=True)
    if target == "spike":
        st.markdown(
            f"Final log-odds **{e['raw_score']:.2f}** → spike probability **{pct(e['prediction'])}** "
            "(probability = 1 / (1 + e^(−log-odds)))."
        )
    else:
        st.markdown(
            f"Final log-ratio **{e['raw_score']:.3f}** → forecast = median × e^{e['raw_score']:.3f} "
            f"= **{rs(pred['median_ref'] * np.exp(e['raw_score']))}**."
        )
    st.caption("EBM is additive: these contributions are the model itself, not an approximation.")
    st.dataframe(
        pd.DataFrame(e["contributions"]).round(4), use_container_width=True, hide_index=True
    )


def page_whatif():
    st.header(f"What-if - {item}, {day:%Y-%m-%d}")
    r = P.row(item, day).iloc[0]
    st.caption(
        "Change an input and see the new spike probability. Because the EBM is additive, only the "
        "terms that use the changed feature move - the change in log-odds is exact."
    )
    editable = {
        "r_lag_0": ("Today's price vs 4-week median (log ratio)", -1.0, 1.5, 0.01),
        "vol_20": ("20-day volatility of daily log returns", 0.0, 0.6, 0.01),
        "ret_10": ("10-day momentum (log return)", -1.0, 1.0, 0.01),
        "days_to_next_holiday": ("Days to next holiday/Poya", 0.0, 40.0, 1.0),
        "basket_ratio": ("Other vegetables vs their medians (log ratio)", -1.0, 1.0, 0.01),
    }
    overrides = {}
    cols = st.columns(2)
    for i, (f, (label, lo, hi, step)) in enumerate(editable.items()):
        if f not in P.clf.features:
            continue
        cur = float(r[f]) if pd.notna(r[f]) else 0.0
        v = cols[i % 2].slider(label, lo, hi, float(np.clip(cur, lo, hi)), step, key=f)
        if abs(v - cur) > 1e-9:
            overrides[f] = v
    w = P.whatif(item, day, overrides) if overrides else None
    c1, c2 = st.columns(2)
    c1.metric("Original spike probability", pct(pred["spike_probability"]))
    if w:
        c2.metric(
            "New spike probability",
            pct(w["new_prediction"]),
            f"{(w['new_prediction'] - w['base_prediction']) * 100:+.1f} pts",
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "term": list(w["delta_by_term"]),
                    "change in log-odds": list(w["delta_by_term"].values()),
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        c2.info("Move a slider to run a what-if.")


def page_insights():
    st.header("Model insights (global)")
    task = st.radio(
        "Model",
        ["clf", "reg"],
        horizontal=True,
        format_func=lambda t: "Spike classifier" if t == "clf" else "Price-ratio regressor",
    )
    imp_p = ROOT / f"reports/xai/importance_{task}.csv"
    if not imp_p.exists():
        st.warning("Run `make explain` to generate explanations.")
        return
    imp = pd.read_csv(imp_p).head(20).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=imp["importance"],
            y=imp["term"],
            orientation="h",
            marker_color=[ORANGE if k == "interaction" else BLUE for k in imp["kind"]],
        )
    )
    fig.update_layout(
        title="Term importance (mean |contribution| on Train); orange = interaction", height=560
    )
    st.plotly_chart(fig, use_container_width=True)
    shapes = sorted((ROOT / "reports/xai").glob(f"shape_{task}_*.csv"))
    if shapes:
        names = [p.stem.replace(f"shape_{task}_", "") for p in shapes]
        term = st.selectbox("Shape function", names)
        tab = pd.read_csv(ROOT / f"reports/xai/shape_{task}_{term}.csv")
        fig = go.Figure()
        if "x_left" in tab:
            fig.add_trace(
                go.Scatter(x=tab["x"], y=tab["upper"], line=dict(width=0), showlegend=False)
            )
            fig.add_trace(
                go.Scatter(
                    x=tab["x"],
                    y=tab["lower"],
                    fill="tonexty",
                    line=dict(width=0),
                    fillcolor="rgba(86,180,233,0.3)",
                    name="bagging spread",
                )
            )
            fig.add_trace(
                go.Scatter(x=tab["x"], y=tab["score"], line=dict(color=BLUE, shape="hv"), name=term)
            )
        else:
            fig.add_trace(
                go.Bar(x=tab["x"].astype(str), y=tab["score"], marker_color=BLUE, name=term)
            )
        fig.update_layout(
            title=f"Learned shape function: {term}",
            xaxis_title=term,
            yaxis_title="contribution",
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)
    for img in sorted((ROOT / "reports/figures").glob(f"xai_interaction_{task}_*.png"))[:3]:
        st.image(str(img))
    if task == "clf" and (ROOT / "reports/figures/xai_seasonal_profile.png").exists():
        st.image(str(ROOT / "reports/figures/xai_seasonal_profile.png"))
    if (ROOT / "reports/figures/xai_ebm_vs_shap.png").exists():
        st.subheader("EBM vs SHAP on Random Forest")
        st.image(str(ROOT / "reports/figures/xai_ebm_vs_shap.png"))


def page_performance():
    st.header("Performance")
    for rel in [
        "reports/tables/test_classification.md",
        "reports/tables/test_regression.md",
        "reports/tables/conformal_coverage.md",
        "reports/tables/ebm_v1_vs_v2.md",
        "reports/tables/test_slices.md",
    ]:
        txt = read_text(rel)
        if txt:
            st.markdown(txt)
    for img in [
        "test_pr_roc.png",
        "test_calibration.png",
        "test_confusion_ebm.png",
        "test_coverage_over_time.png",
        "test_forecast_vs_actual.png",
        "cv_pr_auc_bars.png",
    ]:
        p = ROOT / "reports/figures" / img
        if p.exists():
            st.image(str(p))
    drift = ROOT / "reports/drift_summary.json"
    if drift.exists():
        d = json.loads(drift.read_text())
        st.subheader("Data drift (Train → Test, Evidently)")
        st.metric(
            "Drifted features", f"{d['n_drifted']} / {d['n_columns']} ({d['drift_share']:.0%})"
        )
        st.caption(
            f"Data-driven features (groups A-C) drifted: {d['monitored_drift_share']:.0%} "
            "of monitored features. Calendar features shift by design and are not monitored."
        )
        st.json(d.get("drifted_columns", {}), expanded=False)
        st.markdown(read_text("reports/tables/retraining_policy.md"))
        html = ROOT / "reports/drift.html"
        if html.exists() and st.toggle("Show full Evidently report"):
            st.components.v1.html(html.read_text(), height=800, scrolling=True)


def page_about():
    st.header("About")
    st.markdown(f"""
**Problem.** Vegetable prices at Dambulla swing sharply week to week. This tool gives a
1-week-ahead, *explainable* warning that a vegetable's wholesale price is about to spike
(price in 5 trading days > {P.cfg.targets.spike_threshold:.2f} × its 4-week median), plus a price
forecast with an honest uncertainty interval.

**Data.** `vegetablesSriLanka` (Talagala, Jayarathne & Talagala; GPL-3), compiled from Central
Bank of Sri Lanka Daily Price Reports, {meta["train_period"][0]} → {meta["test_period"][1]}.
No new data is fetched; the app reads frozen artifacts only.

**Method.** Explainable Boosting Machine (a boosted Generalised Additive Model with pairwise
interactions) for both the spike classifier and the price-ratio regressor; split-conformal
prediction intervals calibrated on {meta["calib_period"][0]} → {meta["calib_period"][1]};
compared against naive, logistic/linear, SVM and random-forest baselines with walk-forward CV.

**Limitations.** Advisory only. No weather features. Prices are nominal; market closures leave
gaps. The Test period follows Cyclone Ditwah (Nov 2025) and differs from the training data
(see Performance → drift). Spike definition is a modelling choice.
""")
    card = read_text("reports/model_card.md")
    if card:
        with st.expander("Model card"):
            st.markdown(card)


{
    "Forecast": page_forecast,
    "Why?": page_why,
    "What-if": page_whatif,
    "Model insights": page_insights,
    "Performance": page_performance,
    "About": page_about,
}[page]()
