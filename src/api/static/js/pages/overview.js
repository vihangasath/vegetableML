// Overview: the focused vegetable's outlook (hero), the market board, price chart and drivers.
import { h, api, rs, rskg, pct, spct, f2, ymd, ymdShort, fmtDriver, riskBadge, riskColor, withTip, tok, plot, line, hexA, chartCard, table } from "../lib.js";

let animated = false; // the risk meters grow once, on first paint

const HEADLINE = {
  Low: (i) => `A spike in ${i} next week looks unlikely`,
  Medium: (i) => `${i} has a moderate chance of spiking next week`,
  High: (i) => `${i} is likely to spike next week`,
};

export async function render(S) {
  const [o, d] = await Promise.all([S.outlook(S.date), api("/api/item", { item: S.item, date: S.date })]);
  const cards = [forecastCard(d, S), driversCard(d, S)];
  const node = h("div", {},
    hero(d, S), facts(d), boardSection(o, d, S),
    h("div", { class: "section grid-2" }, cards[0], cards[1]));
  return { node, draw: () => cards[0].draw?.() };
}

function vsMedian(d) { return d.price_today / d.median_ref - 1; }

function hero(d, S) {
  const c = S.ctx;
  const known = d.actual_future_price != null && !d.target_estimated;
  const spiked = known && d.actual_future_price > d.spike_line;
  const lede = h("p", { class: "lede" },
    "On ", h("b", {}, ymd(d.date)), `, ${d.item} sold for `, h("b", {}, rskg(d.price_today)), " at Dambulla, ",
    h("b", {}, `${pct(Math.abs(vsMedian(d)))} ${vsMedian(d) >= 0 ? "above" : "below"}`), ` its 4-week median of ${rskg(d.median_ref)}. `,
    "We expect about ", h("b", {}, rskg(d.price_forecast)), d.target_estimated ? " a week later" : ` on ${ymdShort(d.target_date)}`,
    ` (80% range ${rs(d.interval_80[0])}–${rs(d.interval_80[1])}). A spike means above ${rskg(d.spike_line)}.`,
    known ? [" ", h("b", {}, "What actually happened: "), `${rskg(d.actual_future_price)} — ${spiked ? "a spike" : "no spike"}.`] : null);
  return h("section", { class: "hero enter" },
    h("div", {},
      h("p", { class: "crumb" }, `Outlook for the week after ${ymd(d.date)} · ${d.item} `, h("span", { class: "si" }, d.sinhala)),
      h("h1", { class: "h-page" }, HEADLINE[d.risk_band](d.item)), lede),
    h("div", { class: "hero-fig" },
      h("div", { class: "big num" }, pct(d.spike_probability)),
      h("div", { class: "cap" }, "chance of a spike"),
      h("div", { style: { marginTop: "8px" } }, riskBadge(d.risk_band)),
      h("div", { class: "thr" }, `Warning level ${pct(c.decision_threshold, 1)} · ${d.spike_flag ? "warning issued" : "no warning"}`)));
}

function facts(d) {
  const v = vsMedian(d);
  const fc = d.price_forecast / d.price_today - 1;
  const cell = (k, val, sub) => h("div", { class: "fact" }, h("div", { class: "k" }, k), h("div", { class: "v num" }, val), h("div", { class: "d" }, sub));
  return h("div", { class: "facts enter" },
    cell("Price today", rskg(d.price_today), `${spct(v)} vs 4-week median`),
    cell(d.target_estimated ? "Forecast, 1 week on" : `Forecast for ${ymdShort(d.target_date)}`, rskg(d.price_forecast), `${spct(fc)} vs today`),
    cell("80% range", `${rs(d.interval_80[0])}–${rs(d.interval_80[1])}`, `90%: ${rs(d.interval_90[0])}–${rs(d.interval_90[1])}`),
    cell("Spike line", rskg(d.spike_line), `1.5× the 4-week median`));
}

// ------------------------------------------------------------------ market board
const LO = Math.log(0.4), HI = Math.log(3.2);
const xpos = (r) => Math.min(100, Math.max(0, ((Math.log(Math.max(r, 0.01)) - LO) / (HI - LO)) * 100));

function boardSection(o, d, S) {
  const c = S.ctx;
  const anyKnown = o.rows.some((r) => r.actual_future_price != null && !o.target_estimated);
  const axis = h("div", { class: "axis" }, [[0.5, "0.5×"], [1, "median"], [1.5, "spike line"], [2, "2×"], [3, "3×"]].map(([r, t]) => h("span", { style: { left: xpos(r) + "%" } }, t)));
  const head = h("div", { class: "board-head" }, h("span", {}, "Vegetable"), h("span", {}, "Chance of a spike"), axis, h("span", { style: { textAlign: "right" } }, "Price → forecast"));
  const rows = o.rows.map((r) => boardRow(r, o, S, c));
  const legend = h("div", { class: "board-legend" },
    h("span", {}, h("i", { class: "k-dot" }), "Forecast"), h("span", {}, h("i", { class: "k-bar" }), "80% range"),
    h("span", {}, h("i", { class: "k-tick" }), "Price today"), h("span", {}, h("i", { class: "k-line" }), "Spike line (1.5× median)"),
    anyKnown ? h("span", {}, h("span", { style: { color: "var(--orange)", fontWeight: 700, lineHeight: 1 } }, "×"), "What happened") : null,
    h("span", {}, "Prices are shown as a multiple of each vegetable's 4-week median so all six share one scale."));
  animated = true;
  return h("section", { class: "section enter" },
    h("header", {}, h("h2", { class: "h-sec" }, "Market board"), h("p", { class: "sub small" }, "All six vegetables, highest spike risk first. Select a row to focus it.")),
    h("div", { class: "board" }, head, rows, legend));
}

function boardRow(r, o, S, c) {
  const col = riskColor(r.risk_band);
  const known = r.actual_future_price != null && !o.target_estimated;
  const track = h("div", { class: "track" },
    h("i", { class: "ref", style: { left: xpos(1) + "%" } }), h("i", { class: "ref spike", style: { left: xpos(c.spike_ratio) + "%" } }),
    h("i", { class: "whisk w90", style: { left: xpos(r.ratio_lo90) + "%", width: xpos(r.ratio_hi90) - xpos(r.ratio_lo90) + "%" } }),
    h("i", { class: "whisk", style: { left: xpos(r.ratio_lo80) + "%", width: xpos(r.ratio_hi80) - xpos(r.ratio_lo80) + "%" } }),
    h("i", { class: "today", style: { left: xpos(r.ratio_today) + "%" } }),
    h("i", { class: "pt", style: { left: xpos(r.ratio_forecast) + "%" } }),
    known ? h("span", { class: "real", style: { left: xpos(r.actual_future_price / r.median_ref) + "%" }, "aria-hidden": "true" }, "×") : null);
  if (known) track.lastChild.style.cssText += "font-weight:700;line-height:12px;text-align:center;font-size:16px";
  const fill = h("i", { class: animated ? "" : "grow", style: { width: Math.max(1.5, r.spike_probability * 100) + "%", background: col } });
  const row = h("button", { class: "board-row", type: "button", "aria-pressed": r.item === S.item, "aria-label": `${r.item}: ${pct(r.spike_probability)} chance of a spike, ${r.risk_band} risk. Select to focus.`,
    onClick: () => S.nav({ item: r.item }) },
    h("div", { class: "b-name" }, h("b", {}, r.item), h("span", { class: "si" }, r.sinhala)),
    h("div", { class: "b-risk" },
      h("div", { class: "line" }, h("span", { class: "pct num" }, pct(r.spike_probability)), riskBadge(r.risk_band)),
      h("div", { class: "meter" }, fill, h("u", { style: { left: c.decision_threshold * 100 + "%" }, title: "Warning level" }))),
    track,
    h("div", { class: "b-price num" }, h("div", {}, h("b", {}, rs(r.price_today)), " → ", h("b", {}, rs(r.price_forecast))), h("div", { class: "small muted" }, spct(r.price_forecast / r.price_today - 1) + " expected")));
  return withTip(row, () => [
    { head: `${r.item} · ${r.sinhala}` },
    { key: "Chance of a spike", value: pct(r.spike_probability) },
    { key: "Price today", value: rskg(r.price_today) },
    { key: "Forecast", value: rskg(r.price_forecast) },
    { key: "80% range", value: `${rs(r.interval_80[0])}–${rs(r.interval_80[1])}` },
    known ? { key: "What happened", value: rskg(r.actual_future_price) } : null,
    ...r.reasons.map((x, i) => ({ key: i === 0 ? "Main reason: " + x.label : x.label, value: fmtDriver(x) })),
  ].filter(Boolean));
}

// ------------------------------------------------------------------ forecast chart
function forecastCard(d, S) {
  const c = S.ctx;
  const H = d.history;
  const card = chartCard({
    title: `${d.item}: price and one-week forecast`,
    sub: "Last 90 trading days, the 4-week median, the spike line, and where the model expects the price to land.",
    draw: (el) => {
      const t = tok();
      const last = H.date[H.date.length - 1];
      const tr = [
        { x: H.date, y: H.median.map((m) => m * c.spike_ratio), name: "Spike line", mode: "lines", line: { color: t.crit, width: 1.5, dash: "dash" }, hovertemplate: "Spike line %{y:,.0f}<extra></extra>" },
        { x: H.date, y: H.median, name: "4-week median", mode: "lines", line: { color: t.ink_3, width: 1.5, dash: "dot" }, hovertemplate: "Median %{y:,.0f}<extra></extra>" },
        { x: H.date, y: H.price, name: "Actual price", mode: "lines", line: line(t.ink, 2), hovertemplate: "Price %{y:,.0f}<extra></extra>" },
        { x: [last, d.target_date], y: [d.price_today, d.price_forecast], mode: "lines", line: { color: t.blue, width: 2, dash: "dot" }, showlegend: false, hoverinfo: "skip" },
        { x: [d.target_date, d.target_date], y: d.interval_90, mode: "lines", name: "90% range", line: { color: hexA(t.blue, 0.22), width: 18 }, hovertemplate: `90% range ${rs(d.interval_90[0])}–${rs(d.interval_90[1])}<extra></extra>` },
        { x: [d.target_date, d.target_date], y: d.interval_80, mode: "lines", name: "80% range", line: { color: hexA(t.blue, 0.5), width: 18 }, hovertemplate: `80% range ${rs(d.interval_80[0])}–${rs(d.interval_80[1])}<extra></extra>` },
        { x: [d.target_date], y: [d.price_forecast], mode: "markers", name: "Forecast", marker: { color: t.blue, size: 11, symbol: "diamond", line: { color: t.surface, width: 2 } }, hovertemplate: "Forecast %{y:,.0f}<extra></extra>" },
      ];
      if (d.actual_future_price != null && !d.target_estimated)
        tr.push({ x: [d.target_date], y: [d.actual_future_price], mode: "markers", name: "What happened", marker: { color: t.orange, size: 12, symbol: "x", line: { color: t.orange, width: 2 } }, hovertemplate: "What happened %{y:,.0f}<extra></extra>" });
      const end = new Date(d.target_date + "T00:00:00"); end.setDate(end.getDate() + 5);
      plot(el, tr, { height: 340, hovermode: "x unified", xaxis: { range: [H.date[0], end.toISOString().slice(0, 10)] }, yaxis: { title: { text: "Rs./kg" }, rangemode: "tozero" } });
    },
    tableFn: () => table(
      [{ key: "date", label: "Date", fmt: ymd }, { key: "price", label: "Price (Rs./kg)", fmt: (v) => rs(v) }, { key: "median", label: "4-week median", fmt: (v) => rs(v) }],
      H.date.map((dt, i) => ({ date: dt, price: H.price[i], median: H.median[i] }))),
  });
  return card;
}

// ------------------------------------------------------------------ drivers
function driversCard(d, S) {
  const top = d.drivers.slice(0, 8);
  const max = Math.max(...top.map((x) => Math.abs(x.contribution)), 0.001);
  const rows = top.map((x) => {
    const w = (Math.abs(x.contribution) / max) * 50;
    const bar = h("div", { class: "dbar" }, h("i", { class: x.contribution >= 0 ? "pos" : "neg", style: { width: w + "%" } }));
    const row = h("div", { class: "drv-row", tabindex: "0" },
      h("div", { class: "lab" }, x.label, h("small", {}, fmtDriver(x))), bar);
    return withTip(row, () => [{ head: x.label }, { key: "Current value", value: fmtDriver(x) },
      { key: x.contribution >= 0 ? "Raises risk by" : "Lowers risk by", value: Math.abs(x.contribution).toFixed(2) + " log-odds" }]);
  });
  return h("section", { class: "panel" },
    h("header", {}, h("div", {}, h("h3", {}, "What is moving the risk"), h("p", { class: "sub" }, `Why the model says ${pct(d.spike_probability)}. Each bar is one factor's exact share of the score.`))),
    h("div", { class: "legend" }, h("span", {}, h("i", { class: "sw", style: { background: "var(--raises)" } }), "Raises risk"), h("span", {}, h("i", { class: "sw", style: { background: "var(--lowers)" } }), "Lowers risk")),
    h("div", { class: "drv" }, rows),
    h("p", { class: "note" }, `Starting point ${f2(d.intercept)} + factors = ${f2(d.raw_score)} log-odds → ${pct(d.spike_probability)}. `,
      h("a", { href: "#", onClick: (e) => { e.preventDefault(); S.nav({ page: "explain" }, { replace: false }); } }, "See every factor and try what-ifs")));
}
