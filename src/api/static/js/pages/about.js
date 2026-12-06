// About: what this is, how it works, where the data comes from, what it cannot do.
import { h, api, markdown, ymd } from "../lib.js";

export async function render(S) {
  const A = await api("/api/about");
  const m = A.meta, c = S.ctx;
  const step = (title, text) => h("li", {}, h("b", {}, title + " "), text);
  const node = h("div", {},
    h("section", { class: "enter" },
      h("p", { class: "crumb" }, "Dambulla wholesale market · Sri Lanka"),
      h("h1", { class: "h-page" }, "A one-week warning for vegetable price spikes"),
      h("p", { class: "lede" }, `Vegetable prices at Dambulla can jump by half within a week. Spike Watch estimates the chance that a vegetable's wholesale price will be more than ${c.spike_ratio}× its recent normal a week from now, forecasts the price with an honest range, and shows exactly why.`)),
    h("div", { class: "section grid-eq" },
      h("section", { class: "panel" }, h("h3", {}, "How it works"),
        h("ol", { style: { margin: "10px 0 0", paddingLeft: "20px", display: "grid", gap: "8px", color: "var(--ink-2)" } },
          step("Normal level.", `For each vegetable we take the median wholesale price of the last ${c.baseline_window} trading days.`),
          step("A spike", `means the price ${c.horizon} trading days (about a week) later is above ${c.spike_ratio}× that normal level.`),
          step("The model", "is an Explainable Boosting Machine: a sum of simple curves, one per factor (recent price moves, Colombo and retail prices, other vegetables, holidays and seasons). Because it is additive, each prediction splits exactly into its factors."),
          step("The range", "around each forecast comes from conformal prediction: it is sized from the model's past errors so that about 80% of outcomes land inside."),
          step("Checks.", "Everything was validated by training on the past and testing on the future, never the reverse."))),
      h("section", { class: "panel" }, h("h3", {}, "Data"),
        h("p", { class: "sub", style: { marginTop: "8px" } }, `Daily Dambulla and Pettah wholesale and retail prices for ${m.items.join(", ")} from the vegetablesSriLanka dataset (Talagala, Jayarathne and Talagala, University of Sri Jayewardenepura; GPL-3), compiled from Central Bank of Sri Lanka Daily Price Reports.`),
        h("p", { class: "sub", style: { marginTop: "8px" } }, `Trained on ${ymd(m.train_period[0])} to ${ymd(m.train_period[1])}, range-calibrated on ${ymd(m.calib_period[0])} to ${ymd(m.calib_period[1])}, and tested on ${ymd(m.test_period[0])} to ${ymd(m.test_period[1])}. No prices are fetched while the app runs.`),
        h("p", { class: "small muted", style: { marginTop: "10px", wordBreak: "break-all" } }, `Data fingerprint (SHA-256) ${m.data_sha256}`))),
    h("div", { class: "section" }, h("div", { class: "callout warn" }, h("b", {}, "What it cannot do. "),
      "It sees prices, not weather: a cyclone or flood is invisible until prices react, which is why it missed the first jump after Cyclone Ditwah for some vegetables. It is advisory only. A warning is a probability, and false alarms happen, so combine it with local knowledge before deciding when to harvest or stock.")),
    h("section", { class: "section" }, h("header", {}, h("h2", { class: "h-sec" }, "Model card")), h("div", { class: "panel" }, markdown(A.model_card))),
    h("section", { class: "section" }, h("header", {}, h("h2", { class: "h-sec" }, "Decisions along the way"), h("p", { class: "sub small" }, "Every non-obvious choice, with the reason.")),
      h("div", { class: "panel" }, h("details", {}, h("summary", {}, "Show the decisions log"), markdown(A.decisions)))),
    h("section", { class: "section" }, h("header", {}, h("h2", { class: "h-sec" }, "Technical details")),
      h("div", { class: "panel" }, h("div", { class: "legend" },
        h("span", {}, `Model ${m.model_version}`), h("span", {}, `${m.n_features} factors`), h("span", {}, `code ${String(m.git_commit).slice(0, 7)}`),
        ...Object.entries(m.libraries ?? {}).map(([k, v]) => h("span", {}, `${k} ${v}`))),
      h("p", { class: "note" }, h("a", { href: "/docs", target: "_blank", rel: "noopener" }, "Interactive API documentation"), " · ", h("a", { href: "https://github.com/vihangasath/vegetableML", target: "_blank", rel: "noopener" }, "Source code on GitHub")))));
  return { node };
}
