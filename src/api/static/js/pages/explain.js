// Explain & what-if: the exact term-by-term breakdown, and sliders that re-run the model live.
import { h, api, rskg, pct, f2, spct, ymd, fmtVal, termText, termValue, tok, plot, chartCard, table, clear } from "../lib.js";

let target = "spike"; // "spike" | "price"

export async function render(S) {
  const body = { item: S.item, date: S.date, target };
  const [d, e, feats] = await Promise.all([
    api("/api/item", { item: S.item, date: S.date }),
    api("/explain", {}, { body }),
    api("/api/features", { item: S.item, date: S.date }),
  ]);
  const card = waterfallCard(d, e, S.ctx);
  const node = h("div", {},
    h("section", { class: "enter", style: { marginBottom: "22px" } },
      h("p", { class: "crumb" }, `${d.item} · ${ymd(d.date)}`),
      h("h1", { class: "h-page" }, target === "spike" ? `Why the model says ${pct(d.spike_probability)}` : `Why the forecast is ${rskg(d.price_forecast)}`),
      h("p", { class: "lede" }, explainSentence(d, e)),
      h("div", { style: { marginTop: "14px" } }, seg(S))),
    h("div", { class: "grid-2" }, card, whatIfPanel(d, feats, S)));
  return { node, draw: () => card.draw() };
}

function seg(S) {
  return h("div", { class: "seg", role: "group", "aria-label": "What to explain" },
    [["spike", "Spike risk"], ["price", "Price forecast"]].map(([k, label]) =>
      h("button", { type: "button", "aria-pressed": target === k, onClick: () => { target = k; S.nav({}); } }, label)));
}

function explainSentence(d, e) {
  if (target === "spike")
    return `Every factor adds to or subtracts from a starting score of ${f2(e.intercept)} (an average day, in log-odds). Together they reach ${f2(e.raw_score)}, which converts to a ${pct(e.prediction)} chance that ${d.item} spikes. The model is additive, so these shares are exact, not estimates.`;
  const mult = Math.exp(e.raw_score);
  return `The price forecast starts from the 4-week median (${rskg(d.median_ref)}) and each factor nudges the log of the price ratio. The total is ${f2(e.raw_score, 3)}, so the forecast is ${rskg(d.median_ref * mult)} (${spct(mult - 1)} vs the median). The sum is exact.`;
}

// ------------------------------------------------------------------ waterfall
function waterfallCard(d, e, ctx) {
  const top = e.contributions.slice(0, 12);
  const rest = e.contributions.slice(12);
  const restSum = rest.reduce((a, c) => a + c.contribution, 0);
  const rows = [
    { label: "Starting point", value: e.intercept, measure: "absolute" },
    ...top.map((c) => ({ label: termText(ctx, c.term), value: c.contribution, measure: "relative", term: c })),
    ...(rest.length ? [{ label: `${rest.length} smaller factors`, value: restSum, measure: "relative" }] : []),
    { label: "Final score", value: e.raw_score, measure: "total" },
  ];
  const unit = target === "spike" ? "log-odds" : "log price ratio";
  // keep the value labels clear of the category labels: pad the axis beyond the running total
  let run = 0;
  const totals = rows.filter((r) => r.measure !== "total").map((r) => (run = r.measure === "absolute" ? r.value : run + r.value));
  const pad = (Math.max(...totals, 0) - Math.min(...totals, 0)) * 0.12 + 0.25;
  const xrange = [Math.min(...totals, 0) - pad, Math.max(...totals, 0) + pad];
  return chartCard({
    title: "Every factor, in order of influence",
    sub: `Red bars push ${target === "spike" ? "spike risk" : "the price"} up, blue bars push it down. Units: ${unit}.`,
    tall: true,
    draw: (el) => {
      const t = tok();
      plot(el, [{
        type: "waterfall", orientation: "h", y: rows.map((r) => r.label), x: rows.map((r) => r.value), measure: rows.map((r) => r.measure),
        text: rows.map((r) => (r.measure === "relative" ? (r.value >= 0 ? "+" : "−") + Math.abs(r.value).toFixed(2) : r.value.toFixed(2))),
        textposition: "outside", cliponaxis: false, constraintext: "none",
        increasing: { marker: { color: t.raises } }, decreasing: { marker: { color: t.lowers } },
        totals: { marker: { color: t.ink_3 } }, connector: { line: { color: t.hair_strong, width: 1 } },
        hovertemplate: "%{y}<br>%{x:+.3f} " + unit + "<extra></extra>",
      }], { height: 560, margin: { l: 250, r: 40 }, yaxis: { autorange: "reversed", automargin: true, tickfont: { size: 12, color: t.ink_2 } }, xaxis: { title: { text: unit }, range: xrange, zeroline: true, zerolinecolor: t.hair_strong } });
    },
    tableFn: () => table(
      [{ key: "label", label: "Factor" }, { key: "val", label: "Current value" }, { key: "c", label: `Contribution (${unit})`, fmt: (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3) }],
      e.contributions.map((c) => ({ label: termText(ctx, c.term), val: termValue(ctx, c.term, c.value), c: c.contribution }))),
    note: "Contributions add up exactly to the model's score; this is what 'explainable by design' means for an additive model.",
  });
}

// ------------------------------------------------------------------ what-if
function whatIfPanel(d, feats, S) {
  const state = Object.fromEntries(feats.map((f) => [f.name, f.current]));
  const result = h("div", {}, h("p", { class: "note" }, "Move a slider to see the new risk."));
  const outputs = {};
  let timer, seq = 0;

  const run = () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const over = Object.fromEntries(feats.filter((f) => Math.abs(state[f.name] - f.current) > 1e-9).map((f) => [f.name, state[f.name]]));
      const my = ++seq;
      if (!Object.keys(over).length) { clear(result).append(h("p", { class: "note" }, "Move a slider to see the new risk.")); return; }
      try {
        const w = await api("/whatif", {}, { body: { item: S.item, date: S.date, overrides: over, target: "spike" } });
        if (my !== seq) return;
        const delta = w.new_prediction - w.base_prediction;
        const rows = Object.entries(w.delta_by_term).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 6);
        const max = Math.max(...rows.map((r) => Math.abs(r[1])), 0.001);
        clear(result).append(
          h("div", { class: "wi-result" },
            h("div", {}, h("div", { class: "k" }, "Original"), h("div", { class: "v num" }, pct(w.base_prediction))),
            h("div", {}, h("div", { class: "k" }, "With your changes"), h("div", { class: "v num" }, pct(w.new_prediction)),
              h("div", { class: "small", style: { color: delta >= 0 ? "var(--raises)" : "var(--lowers)", fontWeight: 600 } }, `${delta >= 0 ? "+" : "−"}${Math.abs(delta * 100).toFixed(1)} points`))),
          h("div", { class: "small muted", style: { marginBottom: "6px" } }, "Which factors changed (log-odds)"),
          h("div", { class: "drv" }, rows.map(([name, v]) => h("div", { class: "drv-row" },
            h("div", { class: "lab" }, termText(S.ctx, name)),
            h("div", { class: "dbar" }, h("i", { class: v >= 0 ? "pos" : "neg", style: { width: (Math.abs(v) / max) * 50 + "%" } }))))));
      } catch (err) { clear(result).append(h("div", { class: "error", role: "alert" }, h("b", {}, "Could not re-run the model"), err.message)); }
    }, 140);
  };

  const rows = feats.map((f) => {
    const out = h("output", {}, fmtVal(f.kind, f.current));
    outputs[f.name] = out;
    const input = h("input", { type: "range", min: f.min, max: f.max, step: f.step, value: f.current, "aria-label": f.label,
      onInput: (e) => { state[f.name] = +e.target.value; out.textContent = fmtVal(f.kind, state[f.name]); run(); } });
    return h("div", { class: "wi-row" }, h("label", {}, h("span", {}, f.label), out), input);
  });
  const reset = h("button", { class: "toggle", type: "button", onClick: () => {
    feats.forEach((f) => { state[f.name] = f.current; outputs[f.name].textContent = fmtVal(f.kind, f.current); });
    document.querySelectorAll(".wi input[type=range]").forEach((el, i) => { el.value = feats[i].current; });
    run();
  } }, "Reset");
  return h("section", { class: "panel" },
    h("header", {}, h("div", {}, h("h3", {}, "What if…?"), h("p", { class: "sub" }, "Change today's inputs and watch the spike risk move. Only the factors that use a changed input shift, by exactly the amount shown.")), reset),
    h("div", { class: "wi" }, rows), h("div", { style: { marginTop: "16px", paddingTop: "14px", borderTop: "1px solid var(--hair)" } }, result));
}
