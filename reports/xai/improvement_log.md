# Improvement log (explanation-driven loop)

Each step: observation in the v1 explanations → hypothesis → change → CV before/after.

## 1. Prune unused terms

- **Observation:** dow (0.008), is_imputed_recent (0.008) and days_since_last_holiday (0.014) have the three smallest term importances in the v1 classifier (top term r_lag_0 = 0.44) and are also near the bottom of the regressor ranking.
- **Evidence:** reports/figures/xai_global_importance_clf.png, reports/xai/importance_clf.csv
- **Hypothesis:** They add terms to read but no signal; removing them should not cost accuracy (docs/06 checklist item 6: unused terms).
- **Change:** `{"exclude": ["dow", "is_imputed_recent", "days_since_last_holiday"]}`
- **CV (v1 → this step):** PR-AUC 0.6163 → 0.5985; Brier 0.0934 → 0.0939; MAE 0.2430 → 0.2437
- **Decision:** REVERTED
- **Interpretation:** Reverted: PR-AUC fell 0.018 although the three terms are tiny on their own. days_since_last_holiday takes part in a selected interaction (with is_festival_window); removing it changes which pairs the FAST interaction search picks. Lesson: main-effect importance alone understates a feature's role when it feeds interactions.

## 2. Replace jagged week_of_year by month

- **Observation:** week_of_year is the most jagged main term in BOTH models (total variation 2.8x / 4.2x its range): a plateau in weeks 17-23 plus one-week jumps at weeks 1, 52, 53 with wide bagging bands; it also enters the regressor interaction retail_margin & week_of_year.
- **Evidence:** reports/xai/shape_* (week_of_year); interaction plot retail_margin x week_of_year
- **Hypothesis:** 53 thin weekly bins overfit year-specific events; month + is_festival_window + monsoon_period carry the same seasonality with ~4x more data per bin (checklist items 1 + 4).
- **Change:** `{"exclude": ["week_of_year"]}`
- **CV (v1 → this step):** PR-AUC 0.6163 → 0.6168; Brier 0.0934 → 0.0936; MAE 0.2430 → 0.2420
- **Decision:** KEPT
- **Interpretation:** Kept: simpler model (one jagged 53-bin term gone, along with its regressor interaction) with equal PR-AUC and better regressor MAE/MASE - the weekly bins were fitting noise.

## 3. Coarser bins (max_bins 256 -> 64)

- **Observation:** Continuous shape functions use ~254 bins; tails of retail_margin (around -0.5), r_lag_20, vol_20 and retail_margin_chg5 zig-zag inside wide error bands (total variation 2.5-3.1x the range) where few rows exist.
- **Evidence:** reports/figures/xai_shape_clf_retail_margin.png
- **Hypothesis:** Fine bins let boosting chase noise in sparse regions; 64 bins gives smoother, more stable curves (checklist item 1: jagged shapes -> coarsen max_bins).
- **Change:** `{"params": {"max_bins": 64}}`
- **CV (2. Replace jagged week_of_year by month → this step):** PR-AUC 0.6168 → 0.6116; Brier 0.0936 → 0.0942; MAE 0.2420 → 0.2419
- **Decision:** REVERTED
- **Interpretation:** Reverted: smoother curves and a marginally better regressor, but classifier PR-AUC fell 0.005 - the sharp jump in r_lag_0 / retail_margin near 0 is real signal that 64 bins blur. Jaggedness was confined to sparse tails, where bagging bands already flag it.

## 4. Monotone increasing r_lag_0

- **Observation:** The top term r_lag_0 (today's price vs its 4-week median) rises steadily but dips from +1.15 to +0.8 log-odds between r_lag_0 = 0.75 and 1.2, inside wide error bands.
- **Evidence:** reports/figures/xai_shape_clf_r_lag_0.png
- **Hypothesis:** A price already far above normal should not LOWER the chance it is still > 1.5x the median next week; the dip is sparse-tail noise. Enforce an increasing effect (checklist item 2: economically wrong direction).
- **Change:** `{"monotone": {"r_lag_0": 1}}`
- **CV (2. Replace jagged week_of_year by month → this step):** PR-AUC 0.6168 → 0.6160; Brier 0.0936 → 0.0936; MAE 0.2420 → 0.2430
- **Decision:** REVERTED
- **Interpretation:** Reverted for BOTH models: classifier unchanged (-0.0008), but regressor MAE rose. For the price-ratio forecast a very high price today legitimately predicts mean reversion, so its r_lag_0 curve SHOULD bend - the constraint is only economically right for spike probability. Tested next on the classifier alone.

## 5. Drop z_20 (redundant with r_lag_0)

- **Observation:** z_20 and r_lag_0 are correlated at 0.89 on Train and have similar increasing shapes; the model splits the same 'price is high now' signal across two terms.
- **Evidence:** reports/xai/shape_clf_z_20.csv vs shape_clf_r_lag_0.csv
- **Hypothesis:** Removing the redundant copy makes the explanation clearer (one term owns the signal) at no accuracy cost (checklist item 4: redundant features).
- **Change:** `{"exclude": ["z_20"]}`
- **CV (2. Replace jagged week_of_year by month → this step):** PR-AUC 0.6168 → 0.6093; Brier 0.0936 → 0.0940; MAE 0.2420 → 0.2431
- **Decision:** REVERTED
- **Interpretation:** Reverted: PR-AUC fell 0.008. Despite 0.89 correlation, z_20 (scaled by the 20-day std) and r_lag_0 (scaled by the median) disagree exactly in volatile weeks, which is where spikes happen.

## 6. Monotone increasing r_lag_0 (classifier only)

- **Observation:** Step 4 showed the constraint is neutral for the classifier but wrong for the regressor (mean reversion). The classifier's r_lag_0 dip at 0.75-1.2 remains a sparse-tail artefact.
- **Evidence:** reports/figures/xai_shape_clf_r_lag_0.png vs xai_shape_reg_r_lag_0.png
- **Hypothesis:** Constrain only the spike model: a guaranteed 'higher today -> higher risk' curve is easier to trust and explain, at no accuracy cost.
- **Change:** `{"monotone_clf": {"r_lag_0": 1}}`
- **CV (2. Replace jagged week_of_year by month → this step):** PR-AUC 0.6168 → 0.6160; Brier 0.0936 → 0.0936; MAE 0.2420 → 0.2420
- **Decision:** KEPT
- **Interpretation:** Kept: classifier PR-AUC within tolerance (-0.0008), regressor untouched. The spike model's r_lag_0 curve is now guaranteed non-decreasing, which removes the sparse-tail dip and makes the 'price already high' explanation consistent everywhere.
