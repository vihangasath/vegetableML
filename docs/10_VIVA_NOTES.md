# 10 — Viva Notes (theory the student must be able to explain)

## 1. Why this problem?
Daily vegetable prices at Dambulla swing sharply because supply depends on a few growing regions, weather,
festivals and poor post-harvest handling. A 1-week, explainable warning helps farmers time harvest/sales
and helps analysts see *why* spikes happen. Data is local, public and recent (CBSL reports via the
vegetablesSriLanka package, to June 2026).

## 2. What is a Generalised Additive Model (GAM)?
`g(E[y]) = β0 + f1(x1) + f2(x2) + … + fp(xp)`
- Like linear/logistic regression (covered in lectures), but each feature gets a **flexible curve** `f_j`
  instead of a single weight `w_j`. Linear regression is the special case `f_j(x) = w_j·x`.
- Still additive → each feature's effect can be plotted and read independently.
- `g` is the link function: identity for regression, logit for classification (same sigmoid/log-odds as logistic regression).

## 3. What is an EBM (GA²M)?
- A GAM whose curves `f_j` are learned by **gradient boosting**, plus a small number of pairwise terms `f_ij(xi, xj)`.
- **Cyclic boosting:** in each round, for feature 1 fit a tiny tree on x1 only to the current residuals, add it
  with a small learning rate; then feature 2; … cycle through all features thousands of times. The low
  learning rate + round-robin order stops one feature hogging the signal (helps with correlated features).
- Each feature's trees are summed into a lookup table (piecewise-constant curve over bins).
- **Bagging** (outer bags) repeats this on bootstrap samples and averages → stable curves + error bands.
- **Interaction detection (FAST):** after main effects, rank candidate pairs by how much a pair-tree reduces
  residual error; add the top-k as 2D terms.
- Prediction = intercept + sum of looked-up contributions → exact explanation for free.

## 4. EBM vs Random Forest (expect this question — RF was covered)
| | Random Forest | EBM |
|---|---|---|
| Family | Ensemble of deep trees, majority vote/average | Additive model (GAM) |
| Each tree uses | Many features (random subset per split) | **One feature** (or one pair) |
| Combining | Bagging: independent trees averaged | Boosting: sequential, each fits previous residuals |
| Interactions | Implicit, unlimited, hidden | Explicit, limited (pairs only), visible |
| Explanation | Needs SHAP/LIME (approximate) | Exact, built into the model |
| Speed of prediction | Traverse many deep trees | Table lookups — very fast |
So "uses trees" ≠ "is a random forest": the trees are just a way to learn each 1-D curve.

## 5. Boosting vs bagging (core new concept)
- **Bagging** (lectures): train models in parallel on bootstrap samples, average → reduces variance.
- **Boosting** (new): train models sequentially, each fitting the residual errors (negative gradient of the loss)
  of the current ensemble, scaled by a learning rate → reduces bias. EBM uses boosting to fit curves and
  bagging on top for stability.

## 6. Why not just use logistic regression/SVM/RF?
- Logistic regression: interpretable but only straight-line effects in log-odds → misses thresholds/curves
  (e.g. spike risk jumps sharply once price is 15% above median).
- SVM (RBF): flexible but a black box, probabilities need extra calibration, slow on large data.
- RF: accurate but black box; explanations only post-hoc.
- EBM: near-RF accuracy with exact interpretability → fits a decision-support tool where users must trust the "why".
Back this with the comparison tables (CV + Test).

## 7. Conformal prediction (uncertainty)
- Fit model on Train; on a separate **Calibration** block, compute residuals `|y − ŷ|`; take their
  `(1−α)` quantile `q` (with the (n+1) correction); interval = `ŷ ± q`.
- Guarantee: if calibration and future data are exchangeable, coverage ≥ 1−α — distribution-free, any model.
- Time series break exchangeability (drift, Ditwah) → we show coverage over time and use **adaptive conformal
  inference (ACI)**, which widens/narrows intervals as misses occur.

## 8. Evaluation choices
- Chronological splits + embargo: random splits leak future information in time series and inflate scores.
- PR-AUC as headline: spikes are rare; ROC-AUC can look good even when precision is poor.
- Event-level recall + lead time: users care whether a spike was warned about, and how early.
- Baselines include naive persistence — beating "tomorrow = today" is the real bar.

## 9. Target design
- Ratio to trailing 4-week median (log): removes inflation (2022 crisis), makes "spike" comparable across years/items.
- Spike = future price > 1.5 × median (chosen on Train only: 1.2/1.3/1.5 gave 31.8/25.8/17.2 % positives; only 1.5 is in the 8–20 % range).

## 10. "Improved with explainable features" — what we did
Walk through `reports/xai/improvement_log.md`: e.g. jagged shape → smoothed; wrong-direction effect →
monotone constraint; redundant features → pruned; missing pattern → added interaction; show v1 vs v2 table.

## 11. MLOps story (demo order)
GitHub repo → CI (lint, tests incl. leakage tests) → `train.yml` run with evaluation gate → MLflow runs + registry →
Docker compose (dashboard + API) → deployed dashboard URL → Evidently drift report → retraining policy simulation.

## 12. Limitations to state honestly
- No weather features unless enabled (then: approximate growing-area points, gridded data).
- Prices are nominal; market closures cause gaps; CBSL figures may contain recording errors.
- No new data is fetched, so retraining is demonstrated, not live.
- Spike threshold is a modelling choice; results depend on it (show sensitivity).
- Distribution shift after Cyclone Ditwah.
