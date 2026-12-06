// Track record: the model's forecasts next to what actually happened on data it never saw.
import { h, api, rs, rskg, pct, ymd, ymdShort, tok, plot, hexA, chartCard, table, legendItems } from "../lib.js";

let cache;

export async function render(S) {
  cache ??= await api("/api/timeline");
  const T = cache, it = T.items[S.item], sm = T.summary[S.item];
  const cards = [forecastCard(S.item, it, T), probCard(S.item, it, T), heatCard(T, S)];
  const node = h("div", {},
    h("section", { class: "enter" },
      h("p", { class: "crumb" }, `${S.item} · test period ${ymdShort(S.ctx.periods.test_period[0])} – ${ymdShort(S.ctx.periods.test_period[1])}`),
      h("h1", { class: "h-page" }, "How the warnings did on data the model never saw"),
      h("p", { class: "lede" }, `Each point below is a forecast made one week ahead, using only information available that day, then compared with what ${S.item} actually cost. Nothing here was used to train or tune the model.`)),
    kpis(sm, T, S),
    h("div", { class: "section" }, cards[0]),
    h("div", { class: "section" }, cards[1]),
    h("div", { class: "section" }, cards[2]),
    episodesSection(S.item, it, S));
  return { node, draw: () => cards.forEach((c) => c.draw()) };
}

function kpis(sm, T, S) {
  const all = Object.values(T.summary).reduce((a, x) => ({ spikes: a.spikes + x.spikes, caught: a.caught + x.caught, fa: a.fa + x.false_alarms, w: a.w + x.warnings }), { spikes: 0, caught: 0, fa: 0, w: 0 });
  const cell = (k, v, d) => h("div", { class: "kpi" }, h("div", { class: "k" }, k), h("div", { class: "v num" }, v), h("div", { class: "d" }, d));
  return h("div", { class: "kpis enter", style: { marginTop: "18px" } },
    cell("Spike days", String(sm.spikes), `of ${sm.rows} forecast days for ${S.item}`),
    cell("Warned a week ahead", pct(sm.recall), `${sm.caught} of ${sm.spikes} spike days (all vegetables: ${pct(all.caught / all.spikes)})`),
    cell("False alarms", String(sm.false_alarms), `${pct(sm.precision)} of ${sm.warnings} warnings were right`),
    cell("80% range held", pct(sm.coverage80), "share of outcomes inside the forecast range (target 80%)"));
}

const DAY = 86400e3;
const iso = (ms) => new Date(ms).toISOString().slice(0, 19);
/** Consecutive spike days -> [{x0, x1}] shading rectangles (half a day either side). */
function runs(dates, flags) {
  const out = [];
  let start = null;
  for (let i = 0; i <= dates.length; i++) {
    const on = i < dates.length && flags[i] === 1 && dates[i];
    if (on && start === null) start = i;
    if (!on && start !== null) {
      out.push({ x0: iso(new Date(dates[start] + "T00:00:00") - DAY / 2), x1: iso(+new Date(dates[i - 1] + "T00:00:00") + DAY / 2) });
      start = null;
    }
  }
  return out;
}
function bands(it, T, t) {
  const shapes = runs(it.label_date, it.spike).map((r) => ({ type: "rect", xref: "x", yref: "paper", x0: r.x0, x1: r.x1, y0: 0, y1: 1, fillcolor: t.crit_wash, line: { width: 0 }, layer: "below" }));
  shapes.push({ type: "rect", xref: "x", yref: "paper", x0: T.ditwah[0], x1: T.ditwah[1], y0: 0, y1: 1, fillcolor: hexA(t.ink_3, 0.1), line: { width: 0 }, layer: "below" });
  return shapes;
}
const valid = (it) => it.label_date.map((d, i) => (d ? i : -1)).filter((i) => i >= 0);

function forecastCard(item, it, T) {
  const idx = valid(it);
  const pick = (a) => idx.map((i) => a[i]);
  return chartCard({
    title: `${item}: forecast vs what happened`,
    sub: "Plotted on the day the forecast was about. Red shading marks days the price was above the spike line; grey marks the Cyclone Ditwah aftermath.",
    tall: true,
    draw: (el) => {
      const t = tok(), x = pick(it.label_date);
      plot(el, [
        { x, y: pick(it.lo90), mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
        { x, y: pick(it.hi90), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: hexA(t.blue, 0.13), name: "90% range", hoverinfo: "skip" },
        { x, y: pick(it.lo80), mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
        { x, y: pick(it.hi80), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: hexA(t.blue, 0.26), name: "80% range", hoverinfo: "skip" },
        { x, y: pick(it.forecast), mode: "lines", name: "Forecast a week earlier", line: { color: t.blue, width: 2 }, hovertemplate: "Forecast %{y:,.0f}<extra></extra>" },
        { x, y: pick(it.actual), mode: "lines", name: "What happened", line: { color: t.ink, width: 2 }, hovertemplate: "Actual %{y:,.0f}<extra></extra>" },
      ], { height: 380, hovermode: "x unified", shapes: bands(it, T, t), yaxis: { title: { text: "Rs./kg" }, rangemode: "tozero" } });
    },
    tableFn: () => table(
      [{ key: "d", label: "Day", fmt: ymd }, { key: "a", label: "Actual", fmt: rs }, { key: "f", label: "Forecast", fmt: rs }, { key: "l", label: "80% low", fmt: rs }, { key: "u", label: "80% high", fmt: rs }],
      idx.map((i) => ({ d: it.label_date[i], a: it.actual[i], f: it.forecast[i], l: it.lo80[i], u: it.hi80[i] }))),
  });
}

function probCard(item, it, T) {
  const idx = valid(it);
  const pick = (a) => idx.map((i) => a[i]);
  return chartCard({
    title: `${item}: spike warning issued a week earlier`,
    sub: "The model's chance of a spike, shown on the day it would have happened. Red shading marks real spike days; a good warning rises before them.",
    legend: legendItems([{ color: "var(--blue)", label: "Chance of a spike" }, { color: "var(--ink-3)", label: `Warning level (${pct(T.threshold)})` }, { color: "var(--crit-wash)", label: "A spike happened", box: true }]),
    draw: (el) => {
      const t = tok(), x = pick(it.label_date);
      plot(el, [
        { x, y: pick(it.prob), mode: "lines", name: "Chance of a spike", line: { color: t.blue, width: 2 }, fill: "tozeroy", fillcolor: hexA(t.blue, 0.1), hovertemplate: "%{y:.0%}<extra></extra>" },
        { x: [x[0], x[x.length - 1]], y: [T.threshold, T.threshold], mode: "lines", name: "Warning level", line: { color: t.ink_3, width: 1.5, dash: "dash" }, hoverinfo: "skip" },
      ], { height: 240, showlegend: false, hovermode: "x unified", shapes: bands(it, T, t), yaxis: { range: [0, 1.02], tickformat: ".0%", title: { text: "Chance of a spike" } } });
    },
    tableFn: () => table(
      [{ key: "d", label: "Day", fmt: ymd }, { key: "p", label: "Chance of a spike", fmt: (v) => pct(v) }, { key: "w", label: "Warning issued", fmt: (v) => (v ? "Yes" : "No") }, { key: "s", label: "Spike happened", fmt: (v) => (v ? "Yes" : "No") }],
      idx.map((i) => ({ d: it.label_date[i], p: it.prob[i], w: it.flag[i], s: it.spike[i] }))),
  });
}

function heatCard(T, S) {
  const names = Object.keys(T.items).sort();
  const dates = [...new Set(names.flatMap((n) => T.items[n].label_date.filter(Boolean)))].sort();
  const z = names.map((n) => { const m = new Map(T.items[n].label_date.map((d, i) => [d, i])); return dates.map((d) => (m.has(d) ? T.items[n].prob[m.get(d)] : null)); });
  const marks = names.map((n) => { const m = new Map(T.items[n].label_date.map((d, i) => [d, i])); return dates.map((d) => (m.has(d) && T.items[n].spike[m.get(d)] === 1 ? 1 : 0)); });
  return chartCard({
    title: "All six vegetables at once",
    sub: "Darker means the model saw a higher chance of a spike a week earlier. Orange crosses mark days a spike really happened.",
    draw: (el) => {
      const t = tok();
      const cx = [], cy = [];
      names.forEach((n, r) => dates.forEach((d, c) => { if (marks[r][c]) { cx.push(d); cy.push(n); } }));
      plot(el, [
        { type: "heatmap", x: dates, y: names, z, zmin: 0, zmax: 1, colorscale: [[0, t.seq_1], [0.35, t.seq_2], [0.7, t.seq_3], [1, t.seq_5]], xgap: 1, ygap: 2, hoverongaps: false,
          colorbar: { tickformat: ".0%", thickness: 10, len: 0.9, outlinewidth: 0, tickfont: { color: t.ink_3 } }, hovertemplate: "%{y} · %{x}<br>Chance of a spike %{z:.0%}<extra></extra>" },
        { type: "scatter", mode: "markers", x: cx, y: cy, name: "A spike happened", marker: { symbol: "x", size: 7, color: t.orange, line: { width: 1.5, color: t.orange } }, hovertemplate: "%{y} · %{x}<br>A spike happened<extra></extra>" },
      ], { height: 300, margin: { l: 70 }, yaxis: { autorange: "reversed", showgrid: false }, xaxis: { showgrid: false } });
    },
    tableFn: () => table(
      [{ key: "n", label: "Vegetable" }, ...["spikes", "warnings", "caught", "false_alarms"].map((k) => ({ key: k, label: { spikes: "Spike days", warnings: "Warnings", caught: "Spikes warned", false_alarms: "False alarms" }[k] })), { key: "coverage80", label: "80% range held", fmt: (v) => pct(v) }],
      names.map((n) => ({ n, ...T.summary[n] })), { highlight: (r) => r.n === S.item }),
  });
}

// ------------------------------------------------------------------ spike episodes (a real sequence in time)
function episodes(it, horizon = 5) {
  const out = [];
  const n = it.spike.length;
  let i = 0;
  while (i < n) {
    if (it.spike[i] === 1) {
      let j = i;
      while (j + 1 < n && it.spike[j + 1] === 1) j++;
      const win = [];
      for (let k = Math.max(0, i - horizon); k <= i; k++) if (it.flag[k] === 1) win.push(k);
      const peak = Math.max(...it.actual.slice(i, j + 1).filter((v) => v != null));
      out.push({ start: it.label_date[i], days: j - i + 1, peak, caught: win.length > 0, lead: win.length ? i + horizon - win[0] : null });
      i = j + 1;
    } else i++;
  }
  return out;
}
function episodesSection(item, it, S) {
  const eps = episodes(it, S.ctx.horizon);
  return h("section", { class: "section" },
    h("header", {}, h("h2", { class: "h-sec" }, `${item}: every spike episode`), h("p", { class: "sub small" }, "A run of consecutive spike days is one episode. It counts as warned if the model raised a warning up to a week before it began.")),
    h("div", { class: "panel" }, eps.length ? table(
      [{ key: "start", label: "Spike began", fmt: ymd }, { key: "days", label: "Lasted", fmt: (v) => `${v} trading ${v === 1 ? "day" : "days"}` }, { key: "peak", label: "Peak price", fmt: rskg },
        { key: "caught", label: "Warned in advance?", fmt: (v, r) => (v ? `Yes, ${r.lead} trading days ahead` : "No, missed") }], eps)
      : h("p", { class: "empty" }, `${item} had no spike days in this period.`)));
}
