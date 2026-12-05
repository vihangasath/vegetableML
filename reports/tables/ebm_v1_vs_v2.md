# EBM v1 vs v2 (explanation-driven improvements)

Walk-forward CV on Train only (5 folds, mean over folds). Changes are cumulative; a step is
kept only if classifier PR-AUC does not drop by > 0.002 and regressor MAE does not rise.

| step                                             | kept   |   clf_pr_auc |   clf_roc_auc |   clf_brier |   reg_mae_ratio |   reg_mase |   clf_n_features |
|:-------------------------------------------------|:-------|-------------:|--------------:|------------:|----------------:|-----------:|-----------------:|
| v1                                               | True   |       0.6163 |        0.8682 |      0.0934 |          0.2430 |     0.9659 |               33 |
| 1. Prune unused terms                            | False  |       0.5985 |        0.8682 |      0.0939 |          0.2437 |     0.9686 |               30 |
| 2. Replace jagged week_of_year by month          | True   |       0.6168 |        0.8670 |      0.0936 |          0.2420 |     0.9623 |               32 |
| 3. Coarser bins (max_bins 256 -> 64)             | False  |       0.6116 |        0.8688 |      0.0942 |          0.2419 |     0.9618 |               32 |
| 4. Monotone increasing r_lag_0                   | False  |       0.6160 |        0.8669 |      0.0936 |          0.2430 |     0.9659 |               32 |
| 5. Drop z_20 (redundant with r_lag_0)            | False  |       0.6093 |        0.8659 |      0.0940 |          0.2431 |     0.9664 |               31 |
| 6. Monotone increasing r_lag_0 (classifier only) | True   |       0.6160 |        0.8669 |      0.0936 |          0.2420 |     0.9623 |               32 |

**v1 → v2:** PR-AUC 0.6163 → 0.6160 (-0.0003), Brier 0.0934 → 0.0936, regressor MAE 0.2430 → 0.2420, features 33 → 32.

Final v2 change set (written to config.yaml `ebm:`): `{"exclude": ["week_of_year"], "monotone": {}, "monotone_clf": {"r_lag_0": 1}, "params": {}}`
