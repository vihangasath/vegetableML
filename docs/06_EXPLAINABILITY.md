# 06 — Explainable AI (XAI)

The assignment asks for (a) explainable AI features and (b) models **improved** with explainable features.
We deliver both: glass-box explanations from EBM itself, a post-hoc comparison, and an explicit
explanation-driven improvement loop.

## A. Built-in EBM explanations (`src/explain/ebm_explain.py`)
1. **Global term importances** — `ebm.term_importances()` → bar chart, top 20 terms (`reports/figures/xai_global_importance.png`).
2. **Shape functions** — plot `f_j(x_j)` with bagging error bands for the top ~10 features, e.g. how spike
   log-odds change with `r_lag_0`, `vol_20`, `month`, `days_to_next_holiday`, `rain_sum_14_lag7` (if weather on).
   Save each as PNG + export the underlying values to `reports/xai/shape_<term>.csv` for the UI.
3. **Interaction heatmaps** — for each selected pair term (e.g. `item × month`), a 2D heatmap.
4. **Local explanations** — for any (item, date): intercept + each term's contribution (log-odds or ratio),
   sorted waterfall. Exposed in the API (`/explain`) and UI.
5. **Per-item seasonal profile** — combine `item`, `month`, `item × month` terms into a readable "when does
   this vegetable usually spike" chart.

Also export interpretable outputs via `interpret`'s own dashboard (`show(ebm.explain_global())`) in a notebook
for the viva demo — but the report/UI use our own static figures (dashboard needs a live kernel).

## B. Post-hoc comparison (`src/explain/shap_rf.py`)
- SHAP `TreeExplainer` on the Random Forest baseline: summary (beeswarm) plot and a local waterfall for the
  same example used in A.4.
- Discuss in report: EBM contributions are *exact* (the model is additive); SHAP values for RF are
  *approximations* of a black box and can be unstable for correlated features. Compare top-10 feature
  rankings (Spearman correlation between EBM importances and mean |SHAP|).

## C. What-if analysis
- In the UI: change one input (e.g. today's ratio, days to holiday, 14-day rainfall if weather on) and show
  the new spike probability. Because EBM is additive, the change equals the difference of that term's
  shape function — display this explicitly ("this change adds +0.42 to the log-odds").

## D. Explanation-driven improvement loop (the "models improved with explainable features" requirement)
Run on Train + walk-forward CV only (never peek at Test). Record each step in `reports/xai/improvement_log.md`
with: observation (+ figure), hypothesis, change, CV metric before/after.

Checklist of things to look for in v1 explanations:
1. **Implausible / jagged shape functions** (high variance across bags, e.g. spikes at single bin values)
   → coarsen `max_bins`, raise `min_samples_leaf`, or engineer a smoother feature.
2. **Economically wrong direction** — e.g. more rain in the growing area *lowering* spike risk where agronomy
   says floods cut supply → check lag alignment; if justified, enforce monotonicity
   (`monotone_constraints` or `ebm.monotonize(term, increasing=True)`).
3. **Leakage smell** — a single feature dominating with near-perfect separation → audit its construction.
4. **Redundant features** — near-identical shapes and importances (e.g. `ret_5` vs `r_lag_5`) → drop one
   (`ebm.remove_terms` or rebuild), simpler model, same accuracy.
5. **Missing structure** — residual analysis by item/month shows a pattern the model misses → add a targeted
   feature or force an interaction term (e.g. `item × days_to_next_holiday`).
6. **Unused terms** — near-zero importance → prune (sparsity improves readability).

Deliverable: `reports/tables/ebm_v1_vs_v2.md` — v1 vs v2 CV metrics, number of terms, and which changes
helped. v2 is the model that goes to Test and deployment.

## E. Model card (`reports/model_card.md`)
Intended use, users, data (source, licence, dates), metrics on Test (headline table), known limitations
(no weather by default, data gaps, distribution shift after Ditwah, nominal prices), ethical notes
(warnings are advisory; false alarms could influence harvesting decisions), how to read the explanations.
