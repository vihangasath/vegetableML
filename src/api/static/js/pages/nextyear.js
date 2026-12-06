// Next year: a seasonal outlook ("when is each vegetable usually at risk?"), not a daily forecast.
import { h, api, pct, f2, ymd, ymdShort, tok, plot, hexA, chartCard, table, legendItems } from "../lib.js";

let cache;
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const dayMonth = (d) => ymdShort(d);

export async function render(S) {
  cache ??= await api("/api/seasonal");
  const O = cache, it = O.items[S.item];
  const months = it.months.slice().sort((a, b) => b.mean - a.mean);
  const hi = months[0], lo = months[months.length - 1];
  const win = it.windows[0];
  const cards = [weeklyCard(O, S.item), heatCard(O, S), histCard(O, S.item)];
  const node = h("div", {},
    h("section", { class: "enter" },
      h("p", { class: "crumb" }, `Seasonal outlook for ${O.year} · ${S.item} `, h("span", { class: "si" }, S.ctx.items.find((i) => i.name === S.item)?.sinhala)),
      h("h1", { class: "h-page" }, win ? `${S.item}: watch ${dayMonth(win.start)} to ${dayMonth(win.end)}` : `No season stands out for ${S.item} in ${O.year}`),
      h("p", { class: "lede" }, lede(S.item, it, win, O)),
      h("div", { class: "callout warn", style: { marginTop: "14px" } }, h("b", {}, "A seasonal outlook, not a daily forecast. "),
        `The prices in the data end on ${ymd(O.data_end)}, so nothing after that (weather, shocks, price moves) is known. This page shows how risky each time of year usually is, using ${O.year}'s real holiday dates and conditions from earlier years. Use it to plan which seasons to watch.`)),
    h("div", { class: "kpis enter", style: { marginTop: "18px" } },
      kpi("Riskiest month", MONTHS_LONG[hi.month - 1], `${pct(hi.mean)} chance of a spike on a typical day`),
      kpi("Calmest month", MONTHS_LONG[lo.month - 1], `${pct(lo.mean)} on a typical day`),
      kpi(`Typical day in ${O.year}`, pct(it.average), `across all of ${O.year}; ${pct(it.historical_average)} over the past decade`),
      kpi("Watch windows", String(it.windows.length), it.windows.length ? it.windows.map((w) => `${dayMonth(w.start)}–${dayMonth(w.end)}`).join(", ") : "none")),
    h("div", { class: "section" }, cards[0]),
    h("div", { class: "section grid-eq" }, cards[1], cards[2]),
    watchList(O, S),
    backtestSection(O),
    methodSection(O));
  return { node, draw: () => cards.forEach((c) => c.draw()) };
}

const kpi = (k, v, d) => h("div", { class: "kpi" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v), h("div", { class: "d" }, d));

function lede(item, it, win, O) {
  if (!win) return `On a typical day in ${O.year} the chance of a spike for ${item} is about ${pct(it.average)}, with no stretch standing out from the rest of the year.`;
  const why = [...(win.events.length ? [win.events.join(" and ")] : []), win.monsoon ? `the ${win.monsoon}` : null].filter(Boolean).join(", during ");
  return `On a typical day in ${O.year} the chance of a spike for ${item} is about ${pct(it.average)}. From ${dayMonth(win.start)} to ${dayMonth(win.end)} it rises to about ${pct(win.mean)}, ${f2(win.vs_average, 1)}× the usual${why ? `. That stretch covers ${why}` : ""}.`;
}

// ------------------------------------------------------------------ weekly chart
function weeklyCard(O, item) {
  const it = O.items[item], wk = it.weekly;
  return chartCard({
    title: `${item}: chance of a spike through ${O.year}`,
    sub: "Average chance of a spike next week, for each week of the year. The band shows how much it varied from year to year; shaded stretches are the watch windows.",
    legend: legendItems([{ color: "var(--blue)", label: "Typical chance" }, { color: "var(--blue-wash-2)", label: "Range across past years (middle half)", box: true }, { color: "var(--ink-3)", label: `Yearly average (${pct(it.average)})` }, { color: "var(--crit-wash)", label: "Watch window", box: true }]),
    tall: true,
    draw: (el) => {
      const t = tok();
      const x = wk.start;
      const shapes = it.windows.map((w) => ({ type: "rect", xref: "x", yref: "paper", x0: w.start, x1: w.end, y0: 0, y1: 1, fillcolor: t.crit_wash, line: { width: 0 }, layer: "below" }));
      const annotations = [];
      O.events.forEach((e, i) => {
        shapes.push({ type: "line", xref: "x", yref: "paper", x0: e.date, x1: e.date, y0: 0, y1: 1, line: { color: t.hair_strong, width: 1.5, dash: "dot" } });
        annotations.push({ x: e.date, y: 1, xref: "x", yref: "paper", text: e.label, showarrow: false, yanchor: "bottom", xanchor: i === O.events.length - 1 ? "right" : "center", font: { size: 11.5, color: t.ink_2 } });
      });
      plot(el, [
        { x, y: wk.p25, mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
        { x, y: wk.p75, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: hexA(t.blue, 0.2), name: "Range across past years", hoverinfo: "skip" },
        { x, y: wk.mean, mode: "lines", name: "Typical chance", line: { color: t.blue, width: 2.5 }, hovertemplate: "week of %{x|%d %b}<br>%{y:.0%} typical chance<extra></extra>" },
        { x: [x[0], x[x.length - 1]], y: [it.average, it.average], mode: "lines", line: { color: t.ink_3, width: 1.5, dash: "dot" }, hoverinfo: "skip", showlegend: false },
      ], { height: 400, margin: { t: 26 }, showlegend: false, shapes, annotations, yaxis: { tickformat: ".0%", rangemode: "tozero", title: { text: "Chance of a spike" } }, xaxis: { tickformat: "%b" } });
    },
    tableFn: () => table([{ key: "d", label: "Week starting", fmt: ymd }, { key: "m", label: "Typical chance", fmt: (v) => pct(v) }, { key: "l", label: "Low (past years)", fmt: (v) => pct(v) }, { key: "u", label: "High (past years)", fmt: (v) => pct(v) }],
      wk.start.map((d, i) => ({ d, m: wk.mean[i], l: wk.p25[i], u: wk.p75[i] }))),
    note: "Dotted vertical lines mark the main festivals of the year. The chance is the model's average over comparable days from earlier years, with this year's holiday dates applied.",
  });
}

// ------------------------------------------------------------------ all vegetables by month
function heatCard(O, S) {
  const names = Object.keys(O.items).sort();
  const z = names.map((n) => MONTHS.map((_, m) => O.items[n].months.find((x) => x.month === m + 1)?.mean ?? null));
  return chartCard({
    title: "All six vegetables, month by month",
    sub: "Darker means a higher typical chance of a spike.",
    draw: (el) => {
      const t = tok();
      plot(el, [{ type: "heatmap", x: MONTHS, y: names, z, zmin: 0, xgap: 2, ygap: 2, colorscale: [[0, t.seq_1], [0.35, t.seq_2], [0.7, t.seq_3], [1, t.seq_5]],
        colorbar: { tickformat: ".0%", thickness: 10, len: 0.9, outlinewidth: 0, tickfont: { color: t.ink_3 } }, hovertemplate: "%{y} · %{x}<br>%{z:.0%} typical chance<extra></extra>" }],
      { height: 300, margin: { l: 70 }, yaxis: { autorange: "reversed", showgrid: false }, xaxis: { showgrid: false } });
    },
    tableFn: () => table([{ key: "n", label: "Vegetable" }, ...MONTHS.map((m, i) => ({ key: "m" + i, label: m, fmt: (v) => pct(v) }))],
      names.map((n, r) => ({ n, ...Object.fromEntries(MONTHS.map((_, c) => ["m" + c, z[r][c]])) })), { highlight: (r) => r.n === S.item }),
  });
}

// ------------------------------------------------------------------ outlook vs history
function histCard(O, item) {
  const ms = O.items[item].months.slice().sort((a, b) => a.month - b.month);
  return chartCard({
    title: `${item}: does the outlook match history?`,
    sub: "The outlook for each month next to how often that month actually spiked in 2016–2026.",
    legend: legendItems([{ color: "var(--blue)", label: `${O.year} outlook`, box: true }, { color: "var(--ink-3)", label: "How often it spiked, 2016–2026", box: true }]),
    draw: (el) => {
      const t = tok();
      plot(el, [
        { type: "bar", name: "How often it spiked", x: MONTHS, y: ms.map((m) => m.hist_rate), marker: { color: hexA(t.ink_3, 0.55) }, hovertemplate: "%{x}<br>%{y:.0%} of days spiked in the past<extra></extra>" },
        { type: "bar", name: `${O.year} outlook`, x: MONTHS, y: ms.map((m) => m.mean), marker: { color: t.blue }, hovertemplate: `%{x}<br>%{y:.0%} outlook<extra></extra>` },
      ], { height: 300, barmode: "group", bargap: 0.35, bargroupgap: 0.06, showlegend: false, yaxis: { tickformat: ".0%", rangemode: "tozero" } });
    },
    tableFn: () => table([{ key: "m", label: "Month" }, { key: "o", label: `${O.year} outlook`, fmt: (v) => pct(v) }, { key: "h", label: "Past spike rate", fmt: (v) => pct(v) }], ms.map((m) => ({ m: MONTHS_LONG[m.month - 1], o: m.mean, h: m.hist_rate }))),
  });
}

// ------------------------------------------------------------------ watch list
function watchList(O, S) {
  const rows = Object.entries(O.items).flatMap(([item, v]) => v.windows.map((w) => ({ item, ...w })))
    .sort((a, b) => (a.item === S.item ? -1 : b.item === S.item ? 1 : a.item.localeCompare(b.item) || a.start.localeCompare(b.start)));
  const why = (w) => [...w.events, w.monsoon ? `${w.monsoon}` : null].filter(Boolean).join(" · ") || "–";
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, `Watch list for ${O.year}`), h("p", { class: "sub small" }, `Stretches where the typical chance of a spike is at least ${O.method.watch_ratio}× the vegetable's yearly average.`)),
    h("div", { class: "panel" }, rows.length ? table(
      [{ key: "item", label: "Vegetable" }, { key: "w", label: "From – to", fmt: (_, r) => `${ymdShort(r.start)} – ${ymdShort(r.end)}` }, { key: "mean", label: "Typical chance", fmt: (v) => pct(v) },
        { key: "vs_average", label: "Compared with usual", fmt: (v) => `${f2(v, 1)}×` }, { key: "why", label: "What coincides", fmt: (_, r) => why(r) }], rows, { highlight: (r) => r.item === S.item })
      : h("p", { class: "empty" }, "No stretch stands out.")));
}

// ------------------------------------------------------------------ honesty: how did the same method do last season?
function backtestSection(O) {
  const b = O.backtest;
  const gap = b.spearman_model - b.spearman_history_only;
  const compare = Math.abs(gap) < 0.15 ? "about equally good as" : gap > 0 ? "better than" : "somewhat worse than";
  const verdict = Math.abs(gap) < 0.15 ? "comparable to a simple history average" : gap > 0 ? "better than a simple history average" : "weaker than a simple history average";
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, "How reliable is this?"), h("p", { class: "sub small" }, `The same method was run for ${ymd(b.period[0])} to ${ymd(b.period[1])} using only older data, then compared with what happened (${b.pairs} vegetable-months).`)),
    h("div", { class: "kpis" },
      kpi("Overall spike rate", `${pct(b.predicted_rate)} predicted`, `${pct(b.actual_rate)} actually happened`),
      kpi("Ranking of risky months", `ρ = ${f2(b.spearman_model)}`, `plain past-average baseline: ρ = ${f2(b.spearman_history_only)}`),
      kpi("Typical monthly miss", `${pct(b.mean_abs_error_model)} points`, `plain baseline: ${pct(b.mean_abs_error_history_only)} points`),
      kpi("Verdict", "A guide, not a number", verdict)),
    h("div", { class: "callout", style: { marginTop: "14px" } }, `In that test the seasonal outlook was ${compare} a plain average of earlier years at telling busy months from calm ones, and individual months were off by about ${Math.round(b.mean_abs_error_model * 100)} percentage points, partly because Cyclone Ditwah caused extra spikes in December and January. Use the outlook to decide which seasons deserve attention; do not read the percentages as precise odds.`));
}

function methodSection(O) {
  const step = (a, b) => h("li", {}, h("b", {}, a + " "), b);
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, "How this is made")),
    h("div", { class: "grid-eq" },
      h("section", { class: "panel" }, h("ol", { style: { margin: "4px 0 0", paddingLeft: "20px", display: "grid", gap: "8px", color: "var(--ink-2)" } },
        step("Pick comparable days.", `For each day of ${O.year}, take real days from earlier years within ${O.method.window_days} days of the same date, with their usual price conditions.`),
        step("Move the calendar.", `Replace their dates with ${O.year}'s: weekday, month, monsoon period, and the exact distance to the next holiday, Poya day and festival season.`),
        step("Score them.", `The spike model scores up to ${O.method.n_states} such days per vegetable per day; the average is the typical chance, and the spread across them is the band.`)),
      ),
      h("section", { class: "panel" }, h("h3", {}, `Key dates in ${O.year}`),
        h("ul", { style: { listStyle: "none", padding: 0, margin: "8px 0 0", display: "grid", gap: "6px", color: "var(--ink-2)" } }, O.events.map((e) => h("li", {}, h("b", {}, e.label + " "), ymd(e.date)))),
        h("p", { class: "note" }, "When newer prices are added to the data, run the pipeline again: the Overview then becomes current and this page is refreshed with them."))));
}
