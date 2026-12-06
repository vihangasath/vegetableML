"""Generate reports/model_card.md from metadata.json + metrics.json (docs/06 E).

Generated, not hand-written, so every number in the card matches the latest `make all` run.
"""

from __future__ import annotations

import json

from src.config import Config


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def build(cfg: Config) -> str:
    meta = json.loads(cfg.path("models/metadata.json").read_text())
    m = json.loads(cfg.path("reports/metrics.json").read_text())
    drift_p = cfg.path("reports/drift_summary.json")
    drift = json.loads(drift_p.read_text()) if drift_p.exists() else {}
    c, r = m["classification"], m["regression"]
    e, er = c["ebm_clf"], r["ebm_reg"]
    bb_c, bb_r = m["bootstrap"]["best_baseline_clf"], m["bootstrap"]["best_baseline_reg"]
    cov = m["conformal"]["static"]
    aci = m["conformal"]["adaptive"]
    boot = m["bootstrap"]["pr_auc_diff_ebm_minus_baseline"]
    t = cfg.targets
    lines = [
        "# Model card - Dambulla vegetable price spike early warning",
        "",
        f"Model version **{meta['model_version']}** · git `{meta['git_commit'][:7]}` · "
        f"data SHA-256 `{meta['data_sha256'][:12]}…`",
        "",
        "## Intended use",
        f"- 1-week-ahead ({t.horizon} trading days) warning that a vegetable's Dambulla wholesale "
        f"price will exceed {t.spike_threshold:.2f} × its trailing {t.baseline_window}-day median, "
        "plus a price forecast with conformal intervals.",
        "- Users: farmers (harvest/sale timing), traders (stocking), policy analysts (drivers of spikes).",
        "- **Advisory only.** Not for automated trading or price setting.",
        "",
        "## Model",
        "- Explainable Boosting Machine (`interpret`): classifier (spike) + regressor (log price ratio).",
        f"- Features: {len(meta['features'])} (own-price dynamics, Pettah/retail spreads, "
        "cross-vegetable baskets, Sri Lankan holiday/Poya/festival/season calendar, item). No weather.",
        f"- Tuned by walk-forward CV on Train; decision threshold {_f(meta['models']['ebm_clf']['threshold'])} "
        "chosen as max F1 on walk-forward out-of-fold predictions (Train); split-conformal intervals calibrated on Calibration.",
        "",
        "## Data",
        f"- `vegetablesSriLanka` (Talagala, Jayarathne & Talagala, GPL-3) from CBSL Daily Price Reports; "
        f"items: {', '.join(meta['items'])}.",
        f"- Train {meta['train_period'][0]} → {meta['train_period'][1]}, Calibration "
        f"{meta['calib_period'][0]} → {meta['calib_period'][1]}, Test {meta['test_period'][0]} → "
        f"{meta['test_period'][1]} (chronological, {t.horizon}-day embargo).",
        "",
        "## Test results (evaluated once)",
        "",
        "| | EBM | best baseline | naive persistence |",
        "|---|---|---|---|",
        f"| Spike PR-AUC | {_f(e['pr_auc'])} | {_f(c[bb_c]['pr_auc'])} ({bb_c.rsplit('_', 1)[0]}) | "
        f"{_f(c['naive_persistence_clf']['pr_auc'])} |",
        f"| Spike ROC-AUC | {_f(e['roc_auc'])} | {_f(c[bb_c]['roc_auc'])} | {_f(c['naive_persistence_clf']['roc_auc'])} |",
        f"| F1 / recall @ frozen threshold | {_f(e['f1'])} / {_f(e['recall'])} | {_f(c[bb_c]['f1'])} / "
        f"{_f(c[bb_c]['recall'])} | {_f(c['naive_persistence_clf']['f1'])} / {_f(c['naive_persistence_clf']['recall'])} |",
        f"| Event recall (spike episodes warned) | {_f(e['event_recall'], 2)} | {_f(c[bb_c]['event_recall'], 2)} | "
        f"{_f(c['naive_persistence_clf']['event_recall'], 2)} |",
        f"| Price MAE (Rs./kg) | {_f(er['mae_rs'], 1)} | {_f(r[bb_r]['mae_rs'], 1)} ({bb_r.rsplit('_', 1)[0]}) | "
        f"{_f(r['naive_persistence_reg']['mae_rs'], 1)} |",
        f"| MASE vs persistence | {_f(er['mase'])} | {_f(r[bb_r]['mase'])} | 1.000 |",
        "",
        f"- EBM − best baseline PR-AUC: {_f(boot['estimate'])}, 95% block-bootstrap CI "
        f"[{_f(boot['ci95'][0])}, {_f(boot['ci95'][1])}].",
        f"- Conformal coverage (target 80% / 90%): static {_f(cov['0.8']['coverage'], 2)} / "
        f"{_f(cov['0.9']['coverage'], 2)}; adaptive (ACI) {_f(aci['0.8']['coverage'], 2)} / "
        f"{_f(aci['0.9']['coverage'], 2)}.",
        f"- Evaluation gate (CV): {'PASSED' if m['gate']['passed'] else 'FAILED'}.",
        "",
        "## How to read the explanations",
        "- The EBM's prediction is exactly intercept + sum of term contributions (log-odds for the spike "
        "model, log price ratio for the forecast). Positive = pushes risk/price up.",
        "- Shape functions show each feature's learned effect over its range, with bagging error bands; "
        "wide bands = less certain.",
        "- SHAP values for the random-forest baseline are post-hoc approximations, shown for comparison only.",
        "",
        "## Known limitations",
        "- No weather features (gated pending lecturer approval); supply shocks are seen only through prices.",
        "- Nominal prices; market closures leave gaps (≤2 days forward-filled, longer gaps left missing).",
        f"- Distribution shift: Test follows Cyclone Ditwah (Nov 2025); spike rate differs strongly "
        f"between Train/Calibration/Test. Drifted features Train → Test: "
        f"{drift.get('n_drifted', '-')} of {drift.get('n_columns', '-')} "
        f"(data-driven features: {drift.get('monitored_drift_share', float('nan')):.0%}).",
        "- The decision threshold comes from out-of-fold predictions on Train (the calm Calibration period, ~46 spikes, was rejected as too noisy); the Calibration-optimal value is kept only as a sensitivity check.",
        "- One data-entry outlier fix uses the next day's price (mild look-ahead in cleaning only).",
        "- No new data is fetched: retraining is demonstrated (simulated), not live.",
        "",
        "## Ethical considerations",
        "- False alarms could push farmers to harvest early or traders to over-stock; missed spikes leave "
        "consumers exposed. Warnings should be combined with local knowledge.",
        "- Data are public market aggregates; no personal data are used.",
        "",
    ]
    return "\n".join(lines)


def run(cfg: Config) -> None:
    path = cfg.path("reports/model_card.md")
    path.write_text(build(cfg), "utf-8")
    print(f"[model_card] -> {path}")
