// App shell: hash routing, theme, the single filter row (vegetable + date), page loading.
import { h, $, api, icon, ymd, ymdShort, riskColor } from "./lib.js";

const PAGES = [
  { id: "overview", label: "Overview", icon: "overview", filters: { item: true, date: true } },
  { id: "nextyear", label: "Next year", icon: "calendar", filters: { item: true, dots: false } },
  { id: "explain", label: "Explain & what-if", icon: "explain", filters: { item: true, date: true } },
  { id: "record", label: "Track record", icon: "record", filters: { item: true } },
  { id: "insights", label: "What the model learned", icon: "insights", filters: {} },
  { id: "performance", label: "Performance", icon: "performance", filters: {} },
  { id: "monitoring", label: "Monitoring", icon: "monitoring", filters: {} },
  { id: "about", label: "About", icon: "about", filters: {} },
];

const S = { ctx: null, page: "overview", item: "Beans", date: null, scope: "test", outlooks: new Map(), nav: null };
let renderSeq = 0;

// ------------------------------------------------------------------ theme
function initialTheme() {
  try { const saved = localStorage.getItem("theme"); if (saved) return saved; } catch { /* storage may be blocked */ }
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("theme", t); } catch { /* ignore */ }
}

// ------------------------------------------------------------------ routing
function parseHash() {
  const [path, q] = location.hash.replace(/^#\/?/, "").split("?");
  const p = new URLSearchParams(q || "");
  return { page: PAGES.some((x) => x.id === path) ? path : "overview", item: p.get("item"), date: p.get("date"), scope: p.get("scope") };
}
function writeHash(replace) {
  const q = new URLSearchParams({ item: S.item, date: S.date, scope: S.scope });
  const url = `#/${S.page}?${q}`;
  if (replace) history.replaceState(null, "", url); else history.pushState(null, "", url);
}
export function go(patch, { replace = true } = {}) {
  const pageChanged = patch.page && patch.page !== S.page;
  Object.assign(S, patch);
  writeHash(replace && !pageChanged);
  show();
}
addEventListener("server-warming", (e) => {
  // shown only while the very first request is waiting for a free server to load its model
  const msg = document.querySelector("#app > .empty");
  if (msg) msg.textContent = `The server is waking up and loading the model. On the free plan this can take a minute or two (try ${e.detail + 1})…`;
});
S.nav = go;
S.outlook = outlook;

const datesFor = () => (S.scope === "test" ? S.ctx.test_dates : S.ctx.all_dates);
function snapDate(d) {
  const list = datesFor();
  if (list.includes(d)) return d;
  return list.find((x) => x >= d) || list[list.length - 1];
}
export async function outlook(date) {
  if (!S.outlooks.has(date)) S.outlooks.set(date, api("/api/outlook", { date }));
  return S.outlooks.get(date);
}

// ------------------------------------------------------------------ chrome
function buildRail() {
  const nav = h("nav", { class: "nav", "aria-label": "Pages" }, PAGES.map((p) =>
    h("a", { href: `#/${p.id}?item=${S.item}&date=${S.date}&scope=${S.scope}`, "data-page": p.id, onClick: (e) => { e.preventDefault(); go({ page: p.id }, { replace: false }); } }, icon(p.icon), h("span", {}, p.label))));
  const mark = h("svg", { viewBox: "0 0 32 32", width: 32, height: 32, __svg: true, "aria-hidden": "true" });
  mark.innerHTML = '<rect width="32" height="32" rx="8" fill="#1f3a2f"/><path d="M6 22l6-5 4 3 6-10 4 4" fill="none" stroke="#eda100" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/><circle cx="26" cy="13" r="2.4" fill="#eda100"/>';
  const c = S.ctx;
  return h("aside", { class: "rail" },
    h("div", { class: "brand" }, mark, h("div", {}, h("b", {}, "Spike Watch"), h("span", {}, "Dambulla wholesale, 1 week ahead"))),
    nav,
    h("div", { class: "rail-foot" }, h("b", {}, "Model " + c.model_version), h("br"), "Prices to " + ymd(c.date_range[1]), h("br"), "Advisory only"));
}

function buildTopbar() {
  const page = PAGES.find((p) => p.id === S.page);
  const bar = h("header", { class: "topbar" });
  if (page.filters.item) {
    bar.append(h("div", { class: "chips", role: "group", "aria-label": "Vegetable" }, S.ctx.items.map((it) => {
      const chip = h("button", { class: "chip", type: "button", "aria-pressed": it.name === S.item, "data-item": it.name, onClick: () => go({ item: it.name }) },
        h("span", { class: "dot", style: { background: "var(--hair-strong)" } }), it.name, h("span", { class: "si" }, it.sinhala));
      return chip;
    })));
  } else bar.append(h("b", { class: "h-sec" }, page.label));
  bar.append(themeButton());
  if (page.filters.date) bar.append(dateControls());
  // colour the chips by risk for the chosen date (non-blocking)
  if (page.filters.item && page.filters.dots !== false && S.date) outlook(S.date).then((o) => {
    for (const r of o.rows) {
      const chip = bar.querySelector(`[data-item="${r.item}"] .dot`);
      if (chip) chip.style.background = riskColor(r.risk_band);
    }
  }).catch(() => {});
  return bar;
}

function themeButton() {
  const dark = document.documentElement.dataset.theme === "dark";
  return h("button", { class: "iconbtn", type: "button", "aria-label": dark ? "Switch to light theme" : "Switch to dark theme", title: "Theme",
    onClick: () => { setTheme(dark ? "light" : "dark"); show(); } }, icon(dark ? "sun" : "moon"));
}

function dateControls() {
  const list = datesFor();
  const i = Math.max(0, list.indexOf(S.date));
  const input = h("input", { type: "date", value: S.date, min: list[0], max: list[list.length - 1], "aria-label": "Decision date",
    onChange: (e) => e.target.value && go({ date: snapDate(e.target.value) }) });
  const step = (d) => go({ date: list[Math.min(list.length - 1, Math.max(0, i + d))] });
  const scope = h("div", { class: "scope", role: "group", "aria-label": "Date range" },
    ["test", "all"].map((k) => h("button", { type: "button", "aria-pressed": S.scope === k, onClick: () => { S.scope = k; go({ scope: k, date: snapDate(S.date) }); } }, k === "test" ? "Test period" : "Full history")));
  const range = h("input", { type: "range", min: 0, max: list.length - 1, value: i, "aria-label": "Scrub through dates",
    onInput: (e) => { input.value = list[+e.target.value]; },
    onChange: (e) => go({ date: list[+e.target.value] }) });
  return h("div", { class: "datebar" },
    scope,
    h("button", { class: "iconbtn", type: "button", "aria-label": "Previous trading day", disabled: i === 0, onClick: () => step(-1) }, icon("prev")),
    input,
    h("button", { class: "iconbtn", type: "button", "aria-label": "Next trading day", disabled: i === list.length - 1, onClick: () => step(1) }, icon("next")),
    h("div", { class: "slider-row" }, h("span", {}, ymdShort(list[0])), range, h("span", {}, ymdShort(list[list.length - 1]))));
}

// ------------------------------------------------------------------ render
function errorPanel(err) {
  const hint = err.status === 422
    ? "Pick another date from the trading days in the date control, or switch to the Test period."
    : "Check that the service is running (make api) and that models/ and reports/ exist (make all).";
  return h("div", { class: "error", role: "alert" }, h("b", {}, "This view could not be loaded"), err.message, h("div", { class: "small", style: { marginTop: "6px" } }, hint));
}

async function show() {
  const seq = ++renderSeq;
  const page = PAGES.find((p) => p.id === S.page);
  const main = $("#main");
  const old = $("#page");
  old?.classList.add("is-loading");
  // rebuild the topbar immediately so filters respond without waiting for data
  $("#topbar-slot").replaceChildren(buildTopbar());
  document.querySelectorAll(".nav a").forEach((a) => {
    a.toggleAttribute("aria-current", a.dataset.page === S.page);
    if (a.dataset.page === S.page) a.setAttribute("aria-current", "page");
    a.href = `#/${a.dataset.page}?item=${S.item}&date=${S.date}&scope=${S.scope}`;
  });
  document.title = `${page.label} · Spike Watch`;
  let node, draw;
  try {
    const mod = await import(`./pages/${S.page}.js`);
    ({ node, draw } = await mod.render(S));
  } catch (err) {
    console.error(err);
    node = errorPanel(err);
  }
  if (seq !== renderSeq) return; // a newer navigation superseded this one
  const fresh = h("div", { class: "page", id: "page", tabindex: "-1" }, node);
  old ? old.replaceWith(fresh) : main.append(fresh);
  draw?.();
}

async function boot() {
  setTheme(initialTheme());
  const app = $("#app");
  try {
    S.ctx = await api("/api/context");
  } catch (err) {
    app.replaceChildren(h("div", { class: "page" }, errorPanel(err)));
    return;
  }
  const hs = parseHash();
  S.page = hs.page;
  S.scope = hs.scope === "all" ? "all" : "test";
  S.item = S.ctx.items.some((i) => i.name === hs.item) ? hs.item : "Beans";
  S.date = snapDate(hs.date && datesFor().includes(hs.date) ? hs.date : S.ctx.latest_date);
  if (!datesFor().includes(S.date)) S.scope = "all";
  app.replaceChildren(h("div", { class: "app" }, buildRail(), h("main", { class: "main", id: "main" }, h("div", { id: "topbar-slot" }))));
  writeHash(true);
  addEventListener("popstate", () => {
    const x = parseHash();
    Object.assign(S, { page: x.page, item: x.item || S.item, date: x.date || S.date, scope: x.scope === "all" ? "all" : "test" });
    show();
  });
  show();
}
boot();
