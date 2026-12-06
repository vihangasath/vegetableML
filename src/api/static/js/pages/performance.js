// Performance: test-period scores against simpler models, curves, interval coverage, stress slices.
import { h, api, pct, f2, f3, rs, tok, plot, hexA, chartCard, table, riskIcon, legendItems, clear } from "../lib.js";

let metric = "pr_auc";
const METRICS = {
  pr_auc: { label: "Spike PR-AUC", better: "higher", note: "How well spikes are ranked above non-spikes; spikes are rare, so this is the headline score." },
  roc_auc: { label: "ROC-AUC", better: "higher", note: "Ranking quality ignoring how rare spikes are." },
  f1: { label: "F1 at the warning level", better: "higher", note: "Balance of correct warnings and missed spikes at each model's chosen warning level." },
  event_recall: { label: "Spike episodes warned", better: "higher", note: "Share of spike episodes with a warning up to a week before they began." },
  brier: { label: "Brier score", better: "lower", note: "Accuracy of the probabilities themselves." },
  ece: { label: "Calibration error", better: "lower", note: "How far the stated chance is from how often spikes really happen." },
};
const ENTITY = { ebm_clf: "blue", random_forest_clf: "orange", svm_rbf_clf: "aqua", logistic_clf: "yellow", naive_persistence_clf: "ink_3" };

export async function render(S) {
  const P = await api("/api/performance");
  const cmp = comparisonCard(P, S);
  const curves = [curveCard(P, "pr"), curveCard(P, "calibration")];
  const cov = coverageCard(P);
  const node = h("div", {},
    h("section", { class: "enter" },
      h("p", { class: "crumb" }, `Test period ${S.ctx.periods.test_period[0]} to ${S.ctx.periods.test_period[1]} · model ${P.model_version}`),
      h("h1", { class: "h-page" }, "How well does it work?"),
      h("p", { class: "lede" }, "Every score here comes from prices the model never saw, measured once after all choices were frozen, and set against simpler alternatives, including the rule \"next week will look like today\".")),
    headline(P),
    h("div", { class: "section" }, cmp.node),
    h("div", { class: "section grid-eq" }, curves[0], curves[1]),
    h("div", { class: "section" }, cov),
    tablesSection(P),
    slicesSection(P),
    cvSection(P),
    verdict(P));
  return { node, draw: () => { cmp.draw(); curves.forEach((c) => c.draw()); cov.draw(); } };
}

function headline(P) {
  const e = P.classification.ebm_clf, n = P.classification.naive_persistence_clf, r = P.regression.ebm_reg;
  const c = P.conformal;
  const cell = (k, v, d) => h("div", { class: "kpi" }, h("div", { class: "k" }, k), h("div", { class: "v num" }, v), h("div", { class: "d" }, d));
  return h("div", { class: "kpis enter", style: { marginTop: "18px" } },
    cell("Spike ranking (PR-AUC)", f3(e.pr_auc), `${f3(e.pr_auc - n.pr_auc)} above the "same as today" rule (${f3(n.pr_auc)})`),
    cell("Spike episodes warned", pct(e.event_recall), `median ${e.median_lead_days} trading days ahead; best of all models`),
    cell("Forecast error", pct(1 - r.mase) + " lower", `than assuming next week = today (MASE ${f2(r.mase, 3)})`),
    cell("80% range held", pct(c.static["0.8"].coverage), `fixed intervals; ${pct(c.adaptive["0.8"].coverage)} with adaptive intervals`));
}

// ------------------------------------------------------------------ model comparison
function comparisonCard(P, S) {
  const holder = h("div");
  const node = h("div", {}, holder);
  const make = () => {
    const m = METRICS[metric];
    const rows = Object.entries(P.classification).filter(([, v]) => v[metric] != null).map(([k, v]) => ({ key: k, label: v.label, val: v[metric] }));
    rows.sort((a, b) => (m.better === "higher" ? b.val - a.val : a.val - b.val));
    const card = chartCard({
      title: m.label + " by model",
      sub: `${m.note} ${m.better === "higher" ? "Higher" : "Lower"} is better. The EBM is highlighted.`,
      draw: (el) => {
        const t = tok();
        plot(el, [{ type: "bar", orientation: "h", y: rows.map((r) => r.label), x: rows.map((r) => r.val), width: 0.5,
          marker: { color: rows.map((r) => (r.key === "ebm_clf" ? t.blue : hexA(t.ink_3, 0.55))) }, text: rows.map((r) => r.val.toFixed(3)), textposition: "outside", cliponaxis: false,
          textfont: { color: t.ink_2, size: 12 }, hovertemplate: "%{y}<br>" + m.label + " %{x:.3f}<extra></extra>" }],
        { height: 300, showlegend: false, margin: { l: 150, r: 50 }, yaxis: { autorange: "reversed", automargin: true, tickfont: { size: 12.5, color: t.ink_2 } }, xaxis: { rangemode: "tozero" } });
      },
      tableFn: () => table([{ key: "label", label: "Model" }, { key: "val", label: m.label, fmt: f3 }], rows, { highlight: (r) => r.key === "ebm_clf" }),
    });
    return card;
  };
  let card = make();
  const pick = h("div", { class: "seg", role: "group", "aria-label": "Metric", style: { flexWrap: "wrap", marginBottom: "12px" } },
    Object.entries(METRICS).map(([k, v]) => h("button", { type: "button", "aria-pressed": metric === k, onClick: () => {
      metric = k;
      pick.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", Object.keys(METRICS)[i] === k));
      card = make(); clear(holder).append(card); card.draw();
    } }, v.label)));
  holder.append(card);
  return { node: h("div", {}, pick, node), draw: () => card.draw() };
}

// ------------------------------------------------------------------ curves
function curveCard(P, kind) {
  const C = P.curves;
  const keys = ["ebm_clf", "random_forest_clf", "svm_rbf_clf", "logistic_clf", "naive_persistence_clf"].filter((k) => C.models[k] && (kind === "pr" || C.models[k].calibration));
  const isPR = kind === "pr";
  return chartCard({
    title: isPR ? "Precision vs recall" : "Are the probabilities honest?",
    sub: isPR ? "Higher and further right is better. The dotted line is the base rate: what you get by warning at random." : "When the model says 40%, do about 40% of those days spike? Points on the diagonal mean yes.",
    legend: legendItems(keys.map((k) => ({ color: `var(--${ENTITY[k].replace("_", "-")})`, label: C.models[k].name }))),
    draw: (el) => {
      const t = tok();
      const traces = keys.map((k) => {
        const m = C.models[k], col = t[ENTITY[k]];
        const base = { name: m.name, line: { color: col, width: k === "ebm_clf" ? 2.5 : 1.6, dash: k.startsWith("naive") ? "dot" : "solid" } };
        return isPR ? { ...base, x: m.pr.recall, y: m.pr.precision, mode: "lines", hovertemplate: "recall %{x:.2f} · precision %{y:.2f}<extra>" + m.name + "</extra>" }
          : { ...base, x: m.calibration.predicted, y: m.calibration.observed, mode: "lines+markers", marker: { size: 6, line: { color: t.surface, width: 1.5 } }, hovertemplate: "said %{x:.0%} · happened %{y:.0%}<extra>" + m.name + "</extra>" };
      });
      if (isPR) traces.push({ x: [0, 1], y: [C.base_rate, C.base_rate], mode: "lines", line: { color: t.ink_3, width: 1, dash: "dot" }, hoverinfo: "skip", showlegend: false });
      else traces.push({ x: [0, 1], y: [0, 1], mode: "lines", line: { color: t.ink_3, width: 1, dash: "dot" }, hoverinfo: "skip", showlegend: false });
      plot(el, traces, { height: 340, showlegend: false, xaxis: { title: { text: isPR ? "Recall (spikes caught)" : "Chance the model stated" }, range: [0, 1], tickformat: isPR ? ".0%" : ".0%" }, yaxis: { title: { text: isPR ? "Precision (warnings that were right)" : "How often spikes happened" }, range: [0, 1.02], tickformat: ".0%" } });
    },
    tableFn: () => table([{ key: "m", label: "Model" }, { key: "x", label: isPR ? "Recall" : "Stated chance" }, { key: "y", label: isPR ? "Precision" : "Observed" }],
      keys.flatMap((k) => (isPR ? C.models[k].pr.recall.map((x, i) => ({ m: C.models[k].name, x: pct(x), y: pct(C.models[k].pr.precision[i]) })).filter((_, i) => i % 12 === 0)
        : C.models[k].calibration.predicted.map((x, i) => ({ m: C.models[k].name, x: pct(x), y: pct(C.models[k].calibration.observed[i]) }))))),
  });
}

// ------------------------------------------------------------------ interval coverage
function coverageCard(P) {
  const c = P.conformal;
  const items = Object.entries(c.by_item["0.8"]).sort((a, b) => b[1] - a[1]);
  return chartCard({
    title: "Do the forecast ranges hold?",
    sub: `An 80% range should contain the real price about 80% of the time. Overall it did ${pct(c.static["0.8"].coverage)} with fixed intervals and ${pct(c.adaptive["0.8"].coverage)} with adaptive ones; by vegetable:`,
    draw: (el) => {
      const t = tok();
      plot(el, [{ type: "bar", x: items.map((i) => i[0]), y: items.map((i) => i[1]), width: 0.4, marker: { color: items.map((i) => (i[1] < 0.7 ? t.crit : t.blue)) }, text: items.map((i) => pct(i[1])), textposition: "outside", cliponaxis: false, textfont: { color: t.ink_2 },
        hovertemplate: "%{x}<br>%{y:.0%} of outcomes inside the 80% range<extra></extra>" }],
      { height: 280, showlegend: false, yaxis: { range: [0, 1.08], tickformat: ".0%", title: { text: "Outcomes inside the 80% range" } }, shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0.8, y1: 0.8, line: { color: t.ink_3, width: 1.5, dash: "dash" } }],
        annotations: [{ xref: "paper", x: 1, y: 0.8, xanchor: "right", yanchor: "bottom", text: "target 80%", showarrow: false, font: { color: t.ink_3, size: 11.5 } }] });
    },
    tableFn: () => table([{ key: "item", label: "Vegetable" }, { key: "c80", label: "80% range held", fmt: (v) => pct(v) }, { key: "c90", label: "90% range held", fmt: (v) => pct(v) }], items.map(([item, v]) => ({ item, c80: v, c90: c.by_item["0.9"][item] }))),
    note: "Tomato prices swing far more than the others, so a range sized for the average vegetable is too tight for it. Per-vegetable ranges would be the natural next step.",
  });
}

// ------------------------------------------------------------------ tables
function tablesSection(P) {
  const cls = Object.values(P.classification).sort((a, b) => b.pr_auc - a.pr_auc);
  const reg = Object.values(P.regression).sort((a, b) => a.mae_ratio - b.mae_ratio);
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, "Full scores"), h("p", { class: "sub small" }, "The same test period, every model.")),
    h("div", { class: "panel" }, h("h3", {}, "Spike warning"), table(
      [{ key: "label", label: "Model" }, { key: "pr_auc", label: "PR-AUC", fmt: f3 }, { key: "roc_auc", label: "ROC-AUC", fmt: f3 }, { key: "f1", label: "F1", fmt: f3 }, { key: "precision", label: "Precision", fmt: f3 }, { key: "recall", label: "Recall", fmt: f3 },
        { key: "event_recall", label: "Episodes warned", fmt: (v) => pct(v) }, { key: "brier", label: "Brier", fmt: (v) => (v == null ? "–" : f3(v)) }, { key: "ece", label: "Calib. error", fmt: (v) => (v == null ? "–" : f3(v)) }], cls, { highlight: (r) => r.label === "EBM" })),
    h("div", { class: "panel", style: { marginTop: "18px" } }, h("h3", {}, "Price forecast"), table(
      [{ key: "label", label: "Model" }, { key: "mae_rs", label: "Typical error (Rs./kg)", fmt: (v) => rs(v) }, { key: "mape", label: "Error (%)", fmt: (v) => pct(v) }, { key: "mase", label: "vs next week = today", fmt: (v) => f3(v) },
        { key: "r2", label: "R²", fmt: f3 }, { key: "directional_accuracy", label: "Right direction", fmt: (v) => pct(v) }], reg, { highlight: (r) => r.label === "EBM" }),
    h("p", { class: "note" }, "“vs next week = today” below 1.000 means smaller errors than assuming the price stays put.")));
}

function slicesSection(P) {
  const rows = [["Right after Cyclone Ditwah", P.slices.post_ditwah], ["Rest of the test period", P.slices.rest_of_test], ["Festival seasons", P.slices.festival], ["Normal weeks", P.slices.normal_weeks]]
    .map(([name, s]) => ({ name, ...s }));
  const items = Object.entries(P.per_item).map(([name, s]) => ({ name, ...s }));
  const cols = [{ key: "name", label: "Slice" }, { key: "rows", label: "Rows" }, { key: "spike_rate", label: "Spike rate", fmt: (v) => pct(v) }, { key: "ebm_pr_auc", label: "EBM PR-AUC", fmt: f3 }, { key: "random_forest_pr_auc", label: "Forest PR-AUC", fmt: f3 },
    { key: "ebm_recall", label: "EBM recall", fmt: (v) => pct(v) }, { key: "ebm_mae_ratio", label: "EBM error", fmt: f3 }, { key: "coverage_80", label: "80% range held", fmt: (v) => pct(v) }];
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, "Does it hold up in hard conditions?"), h("p", { class: "sub small" }, "Cyclone Ditwah (late November 2025) changed the market, so the weeks after it are a built-in stress test.")),
    h("div", { class: "panel" }, table(cols, rows)),
    h("div", { class: "panel", style: { marginTop: "18px" } }, h("h3", {}, "By vegetable"), table(cols, items)));
}

function cvSection(P) {
  const cc = P.cv_classification, cr = P.cv_regression;
  const pm = (r, k) => (r[k + "_mean"] == null ? "–" : `${r[k + "_mean"].toFixed(3)} ± ${(r[k + "_std"] ?? 0).toFixed(3)}`);
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, "How the models were chosen"), h("p", { class: "sub small" }, "Before the test period, every model was compared with walk-forward validation: train on the past, score the next 7 months, repeat five times. Mean ± spread across the five rounds.")),
    h("div", { class: "grid-eq" },
      h("div", { class: "panel" }, h("h3", {}, "Spike warning"), table([{ key: "label", label: "Model" }, { key: "pr_auc", label: "PR-AUC", fmt: (_, r) => pm(r, "pr_auc") }, { key: "brier", label: "Brier", fmt: (_, r) => pm(r, "brier") }], cc, { highlight: (r) => r.label === "EBM" })),
      h("div", { class: "panel" }, h("h3", {}, "Price forecast"), table([{ key: "label", label: "Model" }, { key: "mae_ratio", label: "Error", fmt: (_, r) => pm(r, "mae_ratio") }, { key: "mase", label: "vs today", fmt: (_, r) => pm(r, "mase") }], cr, { highlight: (r) => r.label === "EBM" }))));
}

function verdict(P) {
  const b = P.bootstrap, g = P.gate;
  const d = b.pr_auc_diff_ebm_minus_baseline;
  const checks = [["EBM beats the \"same as today\" rule (PR-AUC)", g.ebm_prauc_beats_naive], ["Forecast error below the \"same as today\" rule", g.ebm_mase_below_max], ["Forecast ranges hold on held-out calibration data", g.calib_coverage_80]];
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, "Is the difference real?")),
    h("div", { class: "callout" }, `Against the best baseline (${b.best_baseline_clf.replace("_clf", "").replaceAll("_", " ")}), the EBM's PR-AUC differs by ${(d.estimate >= 0 ? "+" : "−") + Math.abs(d.estimate).toFixed(3)}, with a 95% range of ${d.ci95[0].toFixed(3)} to ${d.ci95[1].toFixed(3)}. The range includes zero, so on this test period the EBM and the best baseline are statistically level. The EBM's case rests on being just as accurate while explaining every prediction exactly.`),
    h("div", { class: "panel", style: { marginTop: "16px" } }, h("h3", {}, "Release checks"), h("ul", { style: { listStyle: "none", padding: 0, margin: "8px 0 0", display: "grid", gap: "8px" } },
      checks.map(([text, c]) => h("li", { style: { display: "flex", gap: "10px", alignItems: "center" } }, riskIcon(c.pass ? "Low" : "High"), h("span", {}, text), h("span", { class: "muted small" }, c.pass ? "passed" : "failed"))))));
}
