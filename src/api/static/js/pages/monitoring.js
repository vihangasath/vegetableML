// Monitoring: has the market drifted, are the ranges holding, and when would the model be retrained?
import { h, api, pct, f3, ymdShort, tok, plot, chartCard, table, riskIcon } from "../lib.js";

export async function render(S) {
  const M = await api("/api/monitoring");
  const pol = M.policy, dr = M.drift;
  const fired = pol.filter((p) => p.retrain);
  const cards = [driftCard(pol), coverageCard(M), skillCard(pol)];
  const node = h("div", {},
    h("section", { class: "enter" },
      h("p", { class: "crumb" }, "Replay of the retraining policy over the test period"),
      h("h1", { class: "h-page" }, "Is the model still on track?"),
      h("p", { class: "lede" }, "A live system would watch for the market changing and for its forecasts getting worse. No new prices arrive in this project, so the same checks are replayed month by month over the test period to show when they would have asked for a retrain.")),
    h("div", { class: "kpis", style: { marginTop: "18px" } },
      kpi("Months that would trigger a retrain", `${fired.length} of ${pol.length}`, fired.length ? fired.map((p) => `${p.month}: ${reasonText(p.reasons)}`).join("; ") : "None"),
      kpi("Features that changed, train → test", `${dr.n_drifted} of ${dr.n_columns}`, `${pct(dr.drift_share)} overall; ${pct(dr.monitored_drift_share)} of the ${dr.n_monitored} price-driven ones`),
      kpi("80% range held, latest 20 days", pct(last(M.rolling_coverage?.static)), `adaptive intervals: ${pct(last(M.rolling_coverage?.adaptive))}`),
      kpi("Monthly drift limit", f3(dr.monthly_drift_limit), `95th percentile of ordinary training months`)),
    h("div", { class: "section" }, cards[0]),
    h("div", { class: "section grid-eq" }, cards[1], cards[2]),
    h("div", { class: "section" }, h("div", { class: "callout" }, h("b", {}, "Why not just count drifted features? "),
      "Daily prices move together, so even a month taken from the training data looks \"drifted\" on 91–100% of features. The drift limit here is instead how unusual ordinary training months are, so a month only counts when it is more unusual than months normally are. Calendar features shift every month by design and are left out.")),
    policySection(pol, M),
    evidentlySection(dr, M),
    gateSection(M.gate));
  return { node, draw: () => cards.forEach((c) => c.draw()) };
}

const last = (a) => (a ? a.filter((v) => v != null).slice(-1)[0] : null);
const kpi = (k, v, d) => h("div", { class: "kpi" }, h("div", { class: "k" }, k), h("div", { class: "v num" }, v), h("div", { class: "d" }, d));
const reasonText = (r) => (r || "").split(",").filter(Boolean).map((x) => ({ drift: "market changed", coverage: "ranges too narrow", below_naive: "warnings below the simple rule" })[x] ?? x).join(" + ");

function driftCard(pol) {
  return chartCard({
    title: "How unusual each month was",
    sub: "Mean distance of price-driven features from their training values. A month above the line is more unusual than ordinary training months.",
    draw: (el) => {
      const t = tok();
      const limit = pol[0]?.drift_limit;
      plot(el, [{ type: "bar", x: pol.map((p) => p.month), y: pol.map((p) => p.drift_score), width: 0.45, marker: { color: pol.map((p) => (p.drift_score > limit ? t.crit : t.blue)) },
        text: pol.map((p) => p.drift_score.toFixed(2)), textposition: "outside", cliponaxis: false, textfont: { color: t.ink_2 }, hovertemplate: "%{x}<br>drift score %{y:.3f}<extra></extra>" }],
      { height: 280, showlegend: false, xaxis: { type: "category" }, yaxis: { rangemode: "tozero", title: { text: "Drift score" } },
        shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: limit, y1: limit, line: { color: t.ink_3, width: 1.5, dash: "dash" } }],
        annotations: [{ xref: "paper", x: 1, y: limit, xanchor: "right", yanchor: "bottom", text: `limit ${limit.toFixed(2)}`, showarrow: false, font: { color: t.ink_3, size: 11.5 } }] });
    },
    tableFn: () => table([{ key: "month", label: "Month" }, { key: "drift_score", label: "Drift score", fmt: f3 }, { key: "drift_limit", label: "Limit", fmt: f3 }], pol),
  });
}

function coverageCard(M) {
  const c = M.rolling_coverage;
  return chartCard({
    title: "Are the forecast ranges holding?",
    sub: "Share of real prices inside the 80% range, over the last 20 trading days. The retrain line is 10 points below target.",
    draw: (el) => {
      const t = tok();
      if (!c) return;
      plot(el, [
        { x: c.date, y: c.static, name: "Fixed intervals", mode: "lines", line: { color: t.blue, width: 2 }, hovertemplate: "Fixed %{y:.0%}<extra></extra>" },
        { x: c.date, y: c.adaptive, name: "Adaptive intervals", mode: "lines", line: { color: t.orange, width: 2 }, hovertemplate: "Adaptive %{y:.0%}<extra></extra>" },
      ], { height: 280, hovermode: "x unified", yaxis: { range: [0.4, 1], tickformat: ".0%" },
        shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0.8, y1: 0.8, line: { color: t.ink_3, width: 1, dash: "dot" } }, { type: "line", xref: "paper", x0: 0, x1: 1, y0: 0.7, y1: 0.7, line: { color: t.crit, width: 1, dash: "dot" } }],
        annotations: [{ xref: "paper", x: 0, y: 0.8, xanchor: "left", yanchor: "bottom", text: "target 80%", showarrow: false, font: { color: t.ink_3, size: 11 } }, { xref: "paper", x: 0, y: 0.7, xanchor: "left", yanchor: "top", text: "retrain below 70%", showarrow: false, font: { color: t.crit, size: 11 } }] });
    },
    tableFn: () => table([{ key: "d", label: "Day", fmt: ymdShort }, { key: "s", label: "Fixed", fmt: (v) => pct(v) }, { key: "a", label: "Adaptive", fmt: (v) => pct(v) }],
      (c?.date ?? []).map((d, i) => ({ d, s: c.static[i], a: c.adaptive[i] })).filter((_, i) => i % 5 === 0)),
  });
}

function skillCard(pol) {
  return chartCard({
    title: "Are the warnings still better than a simple rule?",
    sub: "Spike-ranking score (PR-AUC) over the last 60 days at each month end, EBM against “same as today”. A retrain is asked for if the EBM drops clearly below.",
    draw: (el) => {
      const t = tok();
      plot(el, [
        { x: pol.map((p) => p.month), y: pol.map((p) => p.ebm_pr_auc_60d), name: "EBM", mode: "lines+markers", line: { color: t.blue, width: 2 }, marker: { size: 8, line: { color: t.surface, width: 2 } }, hovertemplate: "EBM %{y:.2f}<extra></extra>" },
        { x: pol.map((p) => p.month), y: pol.map((p) => p.naive_pr_auc_60d), name: "Same as today", mode: "lines+markers", line: { color: t.ink_3, width: 2, dash: "dot" }, marker: { size: 8, line: { color: t.surface, width: 2 } }, hovertemplate: "Rule %{y:.2f}<extra></extra>" },
      ], { height: 280, hovermode: "x unified", xaxis: { type: "category" }, yaxis: { range: [0, 1], title: { text: "PR-AUC, last 60 days" } } });
    },
    tableFn: () => table([{ key: "month", label: "Month" }, { key: "ebm_pr_auc_60d", label: "EBM", fmt: f3 }, { key: "naive_pr_auc_60d", label: "Same as today", fmt: f3 }], pol),
    note: "With only a handful of spikes in a 60-day window, these scores swing a lot; that is why the policy needs a clear margin before it acts.",
  });
}

function policySection(pol, M) {
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, "Month by month"), h("p", { class: "sub small" }, `A retrain is asked for if the drift score passes the limit, the 80% range holds less than ${pct(0.8 - M.thresholds.coverage_drop)} of the time, or the EBM falls more than ${M.thresholds.pr_auc_margin} below the simple rule.`)),
    h("div", { class: "panel" }, table(
      [{ key: "month", label: "Month" }, { key: "drift_score", label: "Drift score", fmt: f3 }, { key: "coverage80_60d", label: "80% range held", fmt: (v) => pct(v) }, { key: "ebm_pr_auc_60d", label: "EBM", fmt: f3 }, { key: "naive_pr_auc_60d", label: "Simple rule", fmt: f3 },
        { key: "retrain", label: "Retrain?", fmt: (v, r) => h("span", { style: { display: "inline-flex", gap: "6px", alignItems: "center" } }, riskIcon(v ? "High" : "Low"), v ? `Yes: ${reasonText(r.reasons)}` : "No") }], pol)));
}

function evidentlySection(dr, M) {
  const cols = Object.entries(dr.drifted_columns ?? {});
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, "Train vs test, feature by feature"), M.has_report ? h("a", { href: "/drift-report", target: "_blank", rel: "noopener" }, "Open the full Evidently report") : null),
    h("div", { class: "panel" },
      h("p", { class: "sub" }, `${dr.n_drifted} of ${dr.n_columns} features look different in the test period (Evidently, per-feature statistical test).`),
      h("details", {}, h("summary", {}, `Features that changed (${cols.length})`), h("div", { class: "legend", style: { marginTop: "6px" } }, cols.map(([c, v]) => h("span", {}, `${c}: ${v}`)))),
      h("details", {}, h("summary", {}, `Features that did not (${dr.stable_columns?.length ?? 0})`), h("div", { class: "legend", style: { marginTop: "6px" } }, (dr.stable_columns ?? []).map((c) => h("span", {}, c))))));
}

function gateSection(g) {
  if (!g) return null;
  const rows = [["EBM spike ranking beats the simple rule", g.ebm_prauc_beats_naive, (c) => `${c.ebm.toFixed(3)} vs ${c.naive.toFixed(3)}`], ["Forecast error below the simple rule", g.ebm_mase_below_max, (c) => `${c.mase.toFixed(3)} (must be below ${c.max})`], ["80% range holds on held-out calibration data", g.calib_coverage_80, (c) => `${pct(c.coverage)} (at least ${pct(c.min)})`]];
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, "Release gate"), h("p", { class: "sub small" }, "These checks run in the training workflow; a failing one stops the release.")),
    h("div", { class: "panel" }, h("ul", { style: { listStyle: "none", padding: 0, margin: 0, display: "grid", gap: "10px" } },
      rows.map(([text, c, fmt]) => h("li", { style: { display: "flex", gap: "10px", alignItems: "center", flexWrap: "wrap" } }, riskIcon(c.pass ? "Low" : "High"), h("b", {}, text), h("span", { class: "muted" }, fmt(c)))))));
}
