// Shared helpers: DOM builder, formatting, tooltip, API client, chart theme, chart card.
// All text from the API goes through textContent (never innerHTML).

const SVG_NS = "http://www.w3.org/2000/svg";

export function h(tag, attrs, ...kids) {
  const el = tag === "svg" || attrs?.__svg ? document.createElementNS(SVG_NS, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "__svg" || v == null) continue;
    if (k.startsWith("aria-") && typeof v === "boolean") { el.setAttribute(k, String(v)); continue; } // aria wants "true"/"false"
    if (v === false) continue;
    if (k === "class") el.setAttribute("class", v);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "text") el.textContent = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
export const s = (tag, attrs, ...kids) => h(tag, { ...attrs, __svg: true }, ...kids);
export const $ = (sel, root = document) => root.querySelector(sel);
export const clear = (el) => { while (el.firstChild) el.removeChild(el.firstChild); return el; };

// ------------------------------------------------------------------ formatting
export const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
export const rs = (x) => (x == null ? "–" : "Rs. " + nf0.format(Math.round(x)));
export const rskg = (x) => (x == null ? "–" : rs(x) + "/kg");
export const pct = (x, d = 0) => (x == null ? "–" : (x * 100).toFixed(d) + "%");
export const spct = (x, d = 0) => (x == null ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x * 100).toFixed(d) + "%");
export const f2 = (x, d = 2) => (x == null ? "–" : Number(x).toFixed(d));
export const f3 = (x) => f2(x, 3);
export const fx = (x) => (x == null ? "–" : x.toFixed(2) + "×");
export function ymd(d) {
  return new Date(d + "T00:00:00").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric" });
}
export function ymdShort(d) {
  return new Date(d + "T00:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" });
}
/** Format a driver's value; interaction terms carry "a & b" values with one kind per part. */
export function fmtDriver(x) {
  if (x.kind !== "pair") return fmtVal(x.kind, x.value);
  const vals = String(x.value).split(" & ");
  return vals.map((v, i) => fmtVal(x.parts?.[i] || "num", v)).join(" · ");
}
/** Plain-language name for a model term ("a & b" interactions become "A × B"). */
export function termText(ctx, term) {
  return term.split(" & ").map((n) => ctx.feature_labels[n]?.label ?? n).join(" × ");
}
/** Format the value(s) a term was evaluated at, using each feature's kind. */
export function termValue(ctx, term, value) {
  const vals = String(value).split(" & ");
  return term.split(" & ").map((n, i) => fmtVal(ctx.feature_labels[n]?.kind || "num", vals[i])).join(" · ");
}
/** Format a feature value according to its kind (see src/features/labels.py). */
export function fmtVal(kind, raw) {
  const v = Number(raw);
  if (kind === "cat" || kind === "pair" || !Number.isFinite(v)) return String(raw);
  switch (kind) {
    case "logratio": return spct(Math.exp(v) - 1);
    case "ratio": return fx(v);
    case "zscore": return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(1) + " σ";
    case "vol": return pct(v, 1) + " a day";
    case "days": return nf0.format(Math.round(v)) + (Math.round(v) === 1 ? " day" : " days");
    case "flag": return v >= 0.5 ? "Yes" : "No";
    default: return Number.isInteger(v) ? String(v) : v.toFixed(2);
  }
}

// ------------------------------------------------------------------ theme tokens
export function tok() {
  const cs = getComputedStyle(document.documentElement);
  const g = (n) => cs.getPropertyValue(n).trim();
  return Object.fromEntries(
    ["sans", "ink", "ink-2", "ink-3", "hair", "hair-strong", "grid", "surface", "raised", "blue", "orange", "aqua", "yellow", "magenta",
     "violet", "good", "warn", "serious", "crit", "raises", "lowers", "neutral", "blue-wash", "blue-wash-2", "crit-wash",
     "seq-1", "seq-2", "seq-3", "seq-4", "seq-5"].map((n) => [n.replace("-", "_"), g("--" + n)]),
  );
}
/** '#rrggbb' + alpha -> 'rgba(...)' (Plotly wants concrete colours, not CSS variables). */
export function hexA(hex, a) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return hex;
  const n = parseInt(m[1], 16);
  return `rgba(${n >> 16}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
}
export const riskColor = (band) => ({ Low: "var(--good)", Medium: "var(--warn)", High: "var(--crit)" })[band];
export const riskHex = (band, t = tok()) => ({ Low: t.good, Medium: t.warn, High: t.crit })[band];

// ------------------------------------------------------------------ icons
export const ICONS = {
  overview: '<rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/>',
  calendar: '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/>',
  explain: '<circle cx="11" cy="11" r="6.5"/><path d="M16 16l5 5"/>',
  record: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  insights: '<path d="M5 20v-9M12 20V4M19 20v-6"/>',
  performance: '<path d="M4 17a8 8 0 1 1 16 0"/><path d="M12 17l4-6"/>',
  monitoring: '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
  about: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/>',
  prev: '<path d="M15 5l-7 7 7 7"/>', next: '<path d="M9 5l7 7-7 7"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  moon: '<path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/>',
};
export function icon(name, cls = "") {
  const el = s("svg", { viewBox: "0 0 24 24", class: cls, "aria-hidden": "true" });
  el.innerHTML = ICONS[name]; // static, trusted markup defined above
  return el;
}
/** Risk status icon: shape + colour, so the band never relies on colour alone. */
export function riskIcon(band) {
  const col = riskColor(band);
  const svg = s("svg", { viewBox: "0 0 16 16", width: 16, height: 16, "aria-hidden": "true", style: { flex: "none" } });
  const paths = {
    Low: `<circle cx="8" cy="8" r="7" fill="${col}"/><path d="M4.8 8.3l2.2 2.2 4.2-4.6" stroke="#fff" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>`,
    Medium: `<path d="M8 1.6L15 14H1z" fill="${col}" stroke="${col}" stroke-width="1" stroke-linejoin="round"/><path d="M8 6v4M8 11.6v.1" stroke="#0b0b0b" stroke-width="1.6" stroke-linecap="round"/>`,
    High: `<path d="M5 1h6l4 4v6l-4 4H5l-4-4V5z" fill="${col}"/><path d="M8 4.5v4.2M8 10.8v.1" stroke="#fff" stroke-width="1.8" stroke-linecap="round"/>`,
  };
  svg.innerHTML = paths[band];
  return svg;
}
export function riskBadge(band) {
  return h("span", { class: "badge" }, riskIcon(band), band + " risk");
}

// ------------------------------------------------------------------ tooltip (HTML marks)
let tipEl;
function tip() {
  if (!tipEl) { tipEl = h("div", { id: "tip", role: "tooltip" }); document.body.append(tipEl); }
  return tipEl;
}
/** rows: [{head}] or [{key, value, color}] */
export function showTip(evt, rows) {
  const t = clear(tip());
  for (const r of rows) {
    if (r.head) t.append(h("div", { class: "th" }, r.head));
    else t.append(h("div", { class: "tr" }, h("span", {}, r.color ? h("i", { style: { background: r.color } }) : null, r.key), h("b", {}, r.value)));
  }
  t.classList.add("on");
  const pad = 14, w = t.offsetWidth, hgt = t.offsetHeight;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + w > innerWidth - 8) x = evt.clientX - w - pad;
  if (y + hgt > innerHeight - 8) y = evt.clientY - hgt - pad;
  t.style.left = Math.max(8, x) + "px";
  t.style.top = Math.max(8, y) + "px";
}
export const hideTip = () => tip().classList.remove("on");
export function withTip(el, rowsFn) {
  el.addEventListener("pointermove", (e) => showTip(e, rowsFn()));
  el.addEventListener("pointerleave", hideTip);
  el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); showTip({ clientX: r.left + 20, clientY: r.bottom }, rowsFn()); });
  el.addEventListener("blur", hideTip);
  return el;
}

// ------------------------------------------------------------------ API
export async function api(path, params = {}, opts = {}) {
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v != null));
  const url = path + (q.toString() ? "?" + q : "");
  const init = opts.body ? { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(opts.body) } : undefined;
  // A freshly started (or woken-up) free server answers 503 "starting" while it loads the model:
  // keep retrying for up to ~6 minutes and tell the page, instead of showing an error.
  for (let attempt = 0; ; attempt++) {
    const res = await fetch(url, init);
    if (res.status === 503 && attempt < 90) {
      window.dispatchEvent(new CustomEvent("server-warming", { detail: attempt }));
      await new Promise((r) => setTimeout(r, 4000));
      continue;
    }
    if (!res.ok) {
      let detail = res.statusText;
      try { const j = await res.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* keep statusText */ }
      const err = new Error(detail); err.status = res.status; throw err;
    }
    return res.json();
  }
}

// ------------------------------------------------------------------ Plotly theme
function merge(a, b) {
  if (b === undefined) return a;
  if (a && b && typeof a === "object" && typeof b === "object" && !Array.isArray(a) && !Array.isArray(b)) {
    const out = { ...a };
    for (const k of Object.keys(b)) out[k] = merge(a[k], b[k]);
    return out;
  }
  return b;
}
export function layout(extra = {}) {
  const t = tok();
  const axis = { gridcolor: t.grid, gridwidth: 1, linecolor: t.hair_strong, zeroline: false, ticks: "", tickfont: { color: t.ink_3, size: 11.5 }, automargin: true, title: { font: { color: t.ink_2, size: 12 }, standoff: 8 } };
  return merge({
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: t.sans, size: 12, color: t.ink_2 },
    margin: { l: 46, r: 14, t: 10, b: 34 },
    xaxis: axis, yaxis: axis,
    hoverlabel: { bgcolor: t.raised, bordercolor: t.hair_strong, font: { family: t.sans, color: t.ink, size: 12.5 }, namelength: -1 },
    legend: { orientation: "h", x: 0, y: 1.14, font: { color: t.ink_2, size: 12 }, bgcolor: "rgba(0,0,0,0)" },
    hovermode: "closest",
  }, extra);
}
export const plotConfig = { displayModeBar: false, responsive: true, scrollZoom: false };
export function plot(el, data, lay) {
  window.Plotly.react(el, data, layout(lay), plotConfig);
  return el;
}
export const line = (color, width = 2, extra = {}) => ({ color, width, shape: "linear", ...extra });

// ------------------------------------------------------------------ tables + chart card
export function table(columns, rows, { highlight } = {}) {
  const head = h("tr", {}, columns.map((c) => h("th", {}, c.label)));
  const body = rows.map((r) => h("tr", { class: highlight?.(r) ? "hl" : "" }, columns.map((c) => h("td", {}, c.fmt ? c.fmt(r[c.key], r) : r[c.key] ?? "–"))));
  return h("div", { class: "tablewrap" }, h("table", { class: "t" }, h("thead", {}, head), h("tbody", {}, body)));
}

/** A titled panel with a chart body and a "table" twin (every chart is also readable as numbers). */
export function chartCard({ title, sub, legend, draw, tableFn, tall = false, note }) {
  const chart = h("div", { class: "chart" + (tall ? " tall" : "") });
  const holder = h("div", {}, chart);
  let showingTable = false;
  const btn = tableFn ? h("button", { class: "toggle", type: "button", "aria-pressed": "false", onClick: () => {
    showingTable = !showingTable;
    btn.setAttribute("aria-pressed", showingTable);
    btn.textContent = showingTable ? "Show chart" : "View as table";
    clear(holder);
    if (showingTable) holder.append(tableFn());
    else { holder.append(chart); requestAnimationFrame(() => window.Plotly?.Plots?.resize(chart)); }
  } }, "View as table") : null;
  const card = h("section", { class: "panel" },
    h("header", {}, h("div", {}, h("h3", {}, title), sub ? h("p", { class: "sub" }, sub) : null), btn),
    legend || null, holder, note ? h("p", { class: "note" }, note) : null);
  card.draw = () => draw(chart);
  return card;
}
export function legendItems(items) {
  return h("div", { class: "legend" }, items.map((i) => h("span", {}, h("i", { class: i.box ? "sw" : "", style: { background: i.color } }), i.label)));
}

// ------------------------------------------------------------------ tiny markdown renderer (trusted local files, still escaped)
export function markdown(src) {
  const root = h("div", { class: "md" });
  const lines = src.split("\n");
  const inline = (txt) => {
    const frag = document.createDocumentFragment();
    const re = /(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\))/g;
    let last = 0, m;
    while ((m = re.exec(txt))) {
      if (m.index > last) frag.append(txt.slice(last, m.index));
      const t = m[0];
      if (t.startsWith("`")) frag.append(h("code", {}, t.slice(1, -1)));
      else if (t.startsWith("**")) frag.append(h("b", {}, t.slice(2, -2)));
      else { const mm = /\[([^\]]+)\]\(([^)]+)\)/.exec(t); frag.append(h("a", { href: mm[2], target: "_blank", rel: "noopener" }, mm[1])); }
      last = m.index + t.length;
    }
    if (last < txt.length) frag.append(txt.slice(last));
    return frag;
  };
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    if (/^#{1,3} /.test(ln)) { const lv = ln.match(/^#+/)[0].length; root.append(h("h" + lv, {}, inline(ln.replace(/^#+ /, "")))); }
    else if (ln.startsWith("|") && lines[i + 1]?.startsWith("|")) {
      const rows = [];
      while (i < lines.length && lines[i].startsWith("|")) { if (!/^\|[\s:|-]+\|?$/.test(lines[i])) rows.push(lines[i].split("|").slice(1, -1).map((c) => c.trim())); i++; }
      i--;
      root.append(h("table", {}, h("thead", {}, h("tr", {}, rows[0].map((c) => h("th", {}, inline(c))))), h("tbody", {}, rows.slice(1).map((r) => h("tr", {}, r.map((c) => h("td", {}, inline(c))))))));
    } else if (/^\s*[-*] /.test(ln)) {
      const ul = h("ul");
      while (i < lines.length && /^\s*[-*] /.test(lines[i])) { ul.append(h("li", {}, inline(lines[i].replace(/^\s*[-*] /, "")))); i++; }
      i--; root.append(ul);
    } else if (ln.trim()) root.append(h("p", {}, inline(ln)));
  }
  return root;
}
