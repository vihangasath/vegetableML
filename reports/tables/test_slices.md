# Test - stress-test slices

Cyclone Ditwah aftermath (2025-11-27 -> 2026-01-31) vs rest; festival windows vs normal weeks.

|              |   ebm_pr_auc |   ebm_recall |   random_forest_pr_auc |   random_forest_recall |   ebm_mae_ratio |   ridge_mae_ratio |    rows |   spike_rate |   coverage_80 |
|:-------------|-------------:|-------------:|-----------------------:|-----------------------:|----------------:|------------------:|--------:|-------------:|--------------:|
| post_ditwah  |        0.727 |        0.833 |                  0.739 |                  0.833 |           0.247 |             0.257 | 252.000 |        0.238 |         0.794 |
| rest_of_test |        0.667 |        0.708 |                  0.673 |                  0.774 |           0.266 |             0.256 | 486.000 |        0.218 |         0.765 |
| festival     |        0.701 |        0.804 |                  0.706 |                  0.804 |           0.263 |             0.259 | 168.000 |        0.274 |         0.774 |
| normal_weeks |        0.668 |        0.733 |                  0.686 |                  0.792 |           0.259 |             0.255 | 570.000 |        0.211 |         0.775 |
