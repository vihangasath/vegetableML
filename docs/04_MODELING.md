# 04 — Modeling

## Core model: Explainable Boosting Machine (EBM)
Package: `interpret` (`from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor`).

EBM is a **Generalised Additive Model with pairwise interactions (GA²M)**:
`g(E[y]) = β0 + Σ_j f_j(x_j) + Σ_(i,j) f_ij(x_i, x_j)`
- Each `f_j` is learned by **cyclic (round-robin) gradient boosting**: in each round, boost a very
  small tree on ONE feature at a time against current residuals, with a tiny learning rate, cycling
  through all features many times. Bagging (`outer_bags`) averages several such models for stability.
- Pairwise terms are selected automatically (FAST algorithm) after main effects are learned.
- Result: an exact, plottable curve per feature — the model *is* the explanation.

### Two EBMs
| Model | Target | Loss | Notes |
|---|---|---|---|
| `ebm_clf` | `y_spike` | log loss | handle imbalance with `sample_weight` (inverse class frequency on Train) — compare with/without |
| `ebm_reg` | `y_ratio` | squared error | used for price forecast + conformal intervals |

### Starting hyperparameters (`config.yaml: ebm:`)
```yaml
ebm:
  interactions: 10          # tune: 0, 5, 10, 20
  max_bins: 256
  learning_rate: 0.01       # tune: 0.005, 0.01, 0.03
  max_rounds: 5000
  early_stopping_rounds: 100
  min_samples_leaf: 4       # tune: 2, 4, 10
  outer_bags: 8
  inner_bags: 0
  random_state: 42
```
Tune with walk-forward CV on Train only (`docs/05`), small grid (≤ 24 combos), select by PR-AUC
(classifier) and MAE (regressor). Log every combo to MLflow.

Verify against the installed `interpret` version: parameter names, `monotone_constraints` support,
`ebm.monotonize(...)`, `ebm.remove_terms(...)`, `ebm.term_importances()`, `explain_global()`, `explain_local()`.

## Uncertainty: conformal prediction
Goal: an interval `[lo, hi]` on `y_ratio` with target coverage `1 − α` (`config: alpha: 0.2` → 80%; also report 90%).

Preferred: **MAPIE ≥ 1.0** — check installed API (v1 uses e.g. `SplitConformalRegressor` with
`.fit()` / `.conformalize()` / `.predict_interval()`, and `TimeSeriesRegressor` for EnbPI/ACI).
Use the fitted EBM as a prefit estimator; conformalize on the **Calibration** block (chronological, after Train).

Fallback (implement anyway in `src/models/conformal.py`, ~30 lines, so results never depend on API drift):
1. residuals `r = |y − ŷ|` on Calibration
2. `q = quantile(r, ceil((n+1)(1−α))/n)`
3. interval `ŷ ± q`
4. Optional adaptive version (ACI): update α online through the Test period using observed misses — report both static and adaptive.

Also apply split-conformal to the classifier to produce **prediction sets** ({no-spike}, {spike}, {both}) at α = 0.1 — report set sizes. (Optional; skip if time is short.)

## Baselines (lecture-covered models — allowed only as comparisons)
All baselines use the same features/splits. Linear/logistic/SVM get standardisation + median imputation +
missing indicators + one-hot `item`, inside a scikit-learn `Pipeline` fitted on Train only.

| Baseline | Classification | Regression |
|---|---|---|
| Naive persistence | `ŷ_spike = 1 if p_t/m_t > threshold` (spike now → spike later) | `ŷ_ratio = log(p_t/m_t)` |
| Seasonal naive | ratio from the same ISO week one year earlier | same |
| Logistic regression | `LogisticRegression(class_weight="balanced", max_iter=2000)` | — |
| Linear regression | — | `LinearRegression` (and Ridge for stability; Ridge is still "linear regression") |
| SVM | `SVC(kernel="rbf", class_weight="balanced", probability=True)`; tune C, gamma | `SVR(kernel="rbf")` |
| Random Forest | `RandomForestClassifier(class_weight="balanced_subsample")` | `RandomForestRegressor` |

SVM on large data can be slow — if Train > ~50k rows, subsample for tuning and note it in DECISIONS.md.

## Optional second "new" model (only if ahead of schedule)
`FIGS` from `imodels` (Fast Interpretable Greedy-Tree Sums, ≤ 20 splits) as an ultra-compact rule model
to discuss the accuracy-vs-readability trade-off. Not required.

## Decision threshold (classifier)
**Implemented:** choose the probability threshold as the max-F1 point on pooled walk-forward out-of-fold predictions
on Train (also report the threshold for precision ≥ 0.6). The Calibration block (6.8 % spikes, ~46 positives) was
rejected as too small and calm; its optimum is stored as a sensitivity check (`reports/DECISIONS.md`). Freeze before touching Test.

## Artifacts (`models/`)
`ebm_clf.pkl`, `ebm_reg.pkl`, `conformal.pkl` (q values / MAPIE object), `baselines/*.pkl`,
`metadata.json` (git hash, data SHA-256, config snapshot, train/calib/test dates, chosen threshold,
library versions, metrics summary). Save with `joblib`.
