// What the model learned: importances, shape functions, seasonality, EBM vs SHAP, improvement story.
import { h, api, pct, f2, f3, tok, plot, hexA, chartCard, table, clear } from "../lib.js";

let task = "clf";

export async function render(S) {
  const I = await api("/api/insights", { task });
  const mainTerms = I.importance.filter((r) => r.kind === "main" && I.shape_terms.some((s) => s.term === r.term));
  const first = mainTerms[0]?.term ?? I.shape_terms[0]?.term;
  const cards = [importanceCard(I)];
  const shape = shapeSection(I, task, first, S);
  const seasonal = task === "clf" ? seasonalCard(I) : null;
  const shap = shapCard(I);
  cards.push(...[seasonal, shap].filter(Boolean));
  const node = h("div", {},
    h("section", { class: "enter" },
      h("p", { class: "crumb" }, "Explainable Boosting Machine"),
      h("h1", { class: "h-page" }, "What the model learned about vegetable prices"),
      h("p", { class: "lede" }, "The model is a sum of simple curves, one per factor, so each can be read directly. Nothing below is an after-the-fact guess about a black box."),
      h("div", { style: { marginTop: "14px" } }, seg(S))),
    h("div", { class: "section" }, cards[0]),
    h("div", { class: "section" }, shape.node),
    seasonal ? h("div", { class: "section" }, seasonal) : null,
    h("div", { class: "section" }, shap),
    interactions(I),
    story(I));
  return { node, draw: () => { cards.forEach((c) => c.draw()); shape.draw(); } };
}

function seg(S) {
  return h("div", { class: "seg", role: "group", "aria-label": "Which model" },
    [["clf", "Spike-risk model"], ["reg", "Price-forecast model"]].map(([k, label]) => h("button", { type: "button", "aria-pressed": task === k, onClick: () => { task = k; S.nav({}); } }, label)));
}

function importanceCard(I) {
  const top = I.importance.slice(0, 15);
  return chartCard({
    title: "Which factors matter most",
    sub: "Average size of each factor's push on the score, across the training data. Orange bars are pairs of factors working together.",
    legend: h("div", { class: "legend" }, h("span", {}, h("i", { class: "sw", style: { background: "var(--blue)" } }), "Single factor"), h("span", {}, h("i", { class: "sw", style: { background: "var(--orange)" } }), "Pair of factors")),
    tall: true,
    draw: (el) => {
      const t = tok();
      plot(el, [{ type: "bar", orientation: "h", y: top.map((r) => r.label), x: top.map((r) => r.importance), marker: { color: top.map((r) => (r.kind === "interaction" ? t.orange : t.blue)) },
        hovertemplate: "%{y}<br>importance %{x:.3f}<extra></extra>", width: 0.6 }],
      { height: 470, margin: { l: 270 }, yaxis: { autorange: "reversed", automargin: true, tickfont: { size: 12, color: t.ink_2 } }, xaxis: { title: { text: "Average push on the score" } }, showlegend: false });
    },
    tableFn: () => table([{ key: "label", label: "Factor" }, { key: "kind", label: "Type", fmt: (v) => (v === "interaction" ? "Pair" : "Single") }, { key: "importance", label: "Importance", fmt: f3 }], I.importance),
  });
}

// ------------------------------------------------------------------ shape explorer
function shapeSection(I, task, first, S) {
  const body = h("div", {});
  let card;
  const select = h("select", { "aria-label": "Factor", onChange: (e) => load(e.target.value) }, I.shape_terms.map((s) => h("option", { value: s.term, selected: s.term === first }, s.label)));
  const holder = h("div", {});
  async function load(term) {
    const sh = await api("/api/shape", { task, term });
    card = shapeCard(sh, task);
    clear(holder).append(card);
    card.draw();
  }
  body.append(
    h("header", { class: "section-head", style: { display: "flex", flexWrap: "wrap", gap: "10px 20px", alignItems: "baseline", justifyContent: "space-between", marginBottom: "12px" } },
      h("div", {}, h("h2", { class: "h-sec" }, "How one factor changes the answer"), h("p", { class: "sub small" }, "The learned curve. Above zero raises the score, below zero lowers it; the band shows how much the 8 bagged models disagree.")),
      h("label", { class: "small" }, "Factor ", select)),
    holder);
  return { node: body, draw: () => first && load(first) };
}
function xTransform(kind) {
  if (kind === "logratio") return { f: (v) => (Math.exp(v) - 1) * 100, title: "% above (+) or below (−) the reference price", suffix: "%" };
  if (kind === "ratio") return { f: (v) => v, title: "multiple of the median (×)", suffix: "×" };
  if (kind === "vol") return { f: (v) => v * 100, title: "volatility (% a day)", suffix: "%" };
  return { f: (v) => v, title: "", suffix: "" };
}
function shapeCard(sh, task) {
  const unit = task === "clf" ? "log-odds of a spike" : "log price ratio";
  const xt = xTransform(sh.kind);
  return chartCard({
    title: sh.label,
    sub: sh.categorical ? "One value per category." : "The curve is flat between data-driven break points (the model's bins).",
    draw: (el) => {
      const t = tok();
      if (sh.categorical) {
        plot(el, [{ type: "bar", x: sh.x, y: sh.score, marker: { color: t.blue }, width: 0.55, error_y: { type: "data", symmetric: false, array: sh.upper.map((u, i) => u - sh.score[i]), arrayminus: sh.score.map((s, i) => s - sh.lower[i]), color: t.ink_3, thickness: 1.2 },
          hovertemplate: "%{x}<br>%{y:+.3f} " + unit + "<extra></extra>" }], { height: 300, showlegend: false, yaxis: { title: { text: unit }, zeroline: true, zerolinecolor: t.hair_strong }, xaxis: { type: "category" } });
        return;
      }
      const x = sh.x_left.map(xt.f), x2 = xt.f(sh.x_right[sh.x_right.length - 1]);
      const xs = [...x, x2], stepY = (a) => [...a, a[a.length - 1]];
      // the outermost bins hold a handful of rows and stretch the axis; zoom to the bulk of the data
      const zoom = x.length > 8 ? [x[1], x[x.length - 3]] : undefined;
      plot(el, [
        { x: xs, y: stepY(sh.lower), mode: "lines", line: { width: 0, shape: "hv" }, showlegend: false, hoverinfo: "skip" },
        { x: xs, y: stepY(sh.upper), mode: "lines", line: { width: 0, shape: "hv" }, fill: "tonexty", fillcolor: hexA(t.blue, 0.2), name: "Disagreement between models", hoverinfo: "skip" },
        { x: xs, y: stepY(sh.score), mode: "lines", line: { color: t.blue, width: 2, shape: "hv" }, name: "Learned effect", hovertemplate: `%{x:.1f}${xt.suffix}<br>%{y:+.3f} ${unit}<extra></extra>` },
      ], { height: 320, showlegend: false, xaxis: { title: { text: xt.title }, ticksuffix: xt.suffix, range: zoom }, yaxis: { title: { text: unit }, zeroline: true, zerolinecolor: t.hair_strong } });
    },
    tableFn: () => table([{ key: "x", label: sh.categorical ? "Category" : "From" }, { key: "s", label: `Effect (${unit})`, fmt: (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3) }, { key: "lo", label: "Low", fmt: f3 }, { key: "hi", label: "High", fmt: f3 }],
      sh.score.map((s, i) => ({ x: sh.categorical ? sh.x[i] : xt.f(sh.x_left[i]).toFixed(2) + xt.suffix, s, lo: sh.lower[i], hi: sh.upper[i] }))),
  });
}

// ------------------------------------------------------------------ seasonality
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function seasonalCard(I) {
  const sea = I.seasonal;
  if (!sea) return null;
  return chartCard({
    title: "When each vegetable tends to spike",
    sub: "Combined effect of the vegetable and the time of year on spike risk. Red months are riskier than average, blue months calmer.",
    draw: (el) => {
      const t = tok();
      const lim = Math.max(...sea.values.flat().map(Math.abs));
      plot(el, [{ type: "heatmap", x: sea.months.map((m) => MONTHS[m - 1]), y: sea.items, z: sea.values, zmin: -lim, zmax: lim, zmid: 0, xgap: 2, ygap: 2,
        colorscale: [[0, t.lowers], [0.5, t.neutral], [1, t.raises]], colorbar: { thickness: 10, len: 0.9, outlinewidth: 0, tickfont: { color: t.ink_3 }, title: { text: "log-odds", font: { size: 11, color: t.ink_3 } } },
        hovertemplate: "%{y} · %{x}<br>%{z:+.2f} log-odds vs average<extra></extra>" }], { height: 290, margin: { l: 70 }, yaxis: { autorange: "reversed", showgrid: false }, xaxis: { showgrid: false } });
    },
    tableFn: () => table([{ key: "item", label: "Vegetable" }, ...MONTHS.map((m, i) => ({ key: "m" + i, label: m, fmt: (v) => (v == null ? "–" : (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2)) }))],
      sea.items.map((it, r) => ({ item: it, ...Object.fromEntries(sea.months.map((m, c) => ["m" + (m - 1), sea.values[r][c]])) }))),
    note: "Learned from the data alone: spike risk peaks around January and April–May (New Year buying, Vesak, monsoon onset) and eases from July to November.",
  });
}

// ------------------------------------------------------------------ EBM vs SHAP
function shapCard(I) {
  const rows = I.ebm_vs_shap ?? [];
  const st = I.ebm_vs_shap_stats;
  return chartCard({
    title: "Glass-box vs after-the-fact explanation",
    sub: `Share of total importance per factor: the EBM's exact numbers against SHAP estimates for a random forest.${st ? ` Rankings agree across all factors (ρ = ${f2(st.spearman_rho_all_features)}) but not in the fine order among the top ones (ρ = ${f2(st.spearman_rho_top_features)}).` : ""}`,
    legend: h("div", { class: "legend" }, h("span", {}, h("i", { class: "sw", style: { background: "var(--blue)" } }), "EBM (exact)"), h("span", {}, h("i", { class: "sw", style: { background: "var(--orange)" } }), "Random forest, SHAP (estimated)")),
    tall: true,
    draw: (el) => {
      const t = tok();
      const ys = rows.map((r) => r.label);
      plot(el, [
        { type: "scatter", mode: "lines", x: rows.flatMap((r) => [r.ebm_share, r.shap_share, null]), y: rows.flatMap((r) => [r.label, r.label, null]), line: { color: t.hair_strong, width: 2 }, hoverinfo: "skip", showlegend: false },
        { type: "scatter", mode: "markers", name: "EBM", x: rows.map((r) => r.ebm_share), y: ys, marker: { color: t.blue, size: 10, line: { color: t.surface, width: 2 } }, hovertemplate: "%{y}<br>EBM %{x:.1%}<extra></extra>" },
        { type: "scatter", mode: "markers", name: "SHAP on random forest", x: rows.map((r) => r.shap_share), y: ys, marker: { color: t.orange, size: 10, line: { color: t.surface, width: 2 } }, hovertemplate: "%{y}<br>SHAP %{x:.1%}<extra></extra>" },
      ], { height: 440, margin: { l: 260 }, showlegend: false, yaxis: { autorange: "reversed", automargin: true, tickfont: { size: 12, color: t.ink_2 } }, xaxis: { tickformat: ".0%", title: { text: "Share of total importance" }, rangemode: "tozero" } });
    },
    tableFn: () => table([{ key: "label", label: "Factor" }, { key: "ebm_share", label: "EBM", fmt: (v) => pct(v, 1) }, { key: "shap_share", label: "Random forest (SHAP)", fmt: (v) => pct(v, 1) }], rows),
    note: "SHAP splits credit between correlated factors differently from the EBM, which is why it can rank them differently. For a black-box model that splitting is an estimate; for the EBM it is the model itself.",
  });
}

function interactions(I) {
  if (!I.interaction_figures?.length) return null;
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, "Pairs of factors that work together"), h("p", { class: "sub small" }, "The strongest interactions the model found. Red cells raise the score, blue cells lower it.")),
    h("div", { class: "grid-3" }, I.interaction_figures.map((f) => h("figure", { style: { margin: 0 } },
      h("img", { src: "/figures/" + f, alt: `Interaction: ${f.replace(/^xai_interaction_(clf|reg)_/, "").replace(".png", "").replaceAll("_x_", " × ").replaceAll("_", " ")}`, style: { width: "100%", background: "#fff", borderRadius: "8px", border: "1px solid var(--hair)" } }),
      h("figcaption", { class: "note" }, f.replace(/^xai_interaction_(clf|reg)_/, "").replace(".png", "").replaceAll("_x_", " × ").replaceAll("_", " "))))));
}

// ------------------------------------------------------------------ improvement story
function story(I) {
  const steps = I.improvement;
  if (!steps) return null;
  const v1 = steps[0];
  const kept = steps.filter((s) => s.kept && s.title);
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, "How the model was improved by reading its explanations"),
      h("p", { class: "sub small" }, `Six ideas came from reading the first model's curves. Each was tested on past data only, and kept only if it did not hurt. ${kept.length} survived (version 2).`)),
    h("div", { class: "panel" }, h("ol", { class: "steps" },
      h("li", { class: "step kept" }, h("span", { class: "no" }, "0"), h("div", {},
        h("h4", {}, "Version 1: all 33 factors", h("span", { class: "tag kept" }, "Starting point")),
        h("p", {}, "The first model, tuned but unchanged."), h("div", { class: "res" }, h("span", {}, `Spike PR-AUC ${f3(v1.pr_auc)}`), h("span", {}, `Forecast error ${f3(v1.mae_ratio)}`)))),
      steps.slice(1).map((s, i) => h("li", { class: "step" + (s.kept ? " kept" : "") }, h("span", { class: "no" }, String(i + 1)), h("div", {},
        h("h4", {}, s.title, h("span", { class: "tag" + (s.kept ? " kept" : "") }, s.kept ? "Kept" : "Reverted")),
        h("p", {}, h("b", {}, "What we saw: "), s.observation), h("p", {}, h("b", {}, "What we tried: "), s.hypothesis),
        h("div", { class: "res" }, h("span", {}, `Spike PR-AUC ${f3(s.pr_auc)}`), h("span", {}, `Forecast error ${f3(s.mae_ratio)}`), h("span", {}, `${s.n_features} factors`)),
        s.interpretation ? h("p", {}, h("b", {}, "What it taught us: "), s.interpretation.replace(/^(Kept|Reverted)[^:]*: /, "")) : null))))));
}
