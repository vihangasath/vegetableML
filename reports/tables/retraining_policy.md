# Retraining policy simulation (Test period, monthly)

Drift score = mean normalised Wasserstein distance of the data-driven features (groups A-C) between a Test month and Train. Limit = 95% quantile of the same score over Train months (each vs Train without it) = 0.714.

Retrain if drift score > limit, OR rolling 60-day 80% coverage < 70%, OR rolling 60-day EBM PR-AUC < naive − 0.02.

| month   |   drift_score |   drift_limit |   coverage80_60d |   ebm_pr_auc_60d |   naive_pr_auc_60d | retrain   | reasons     |
|:--------|--------------:|--------------:|-----------------:|-----------------:|-------------------:|:----------|:------------|
| 2025-12 |         0.688 |         0.714 |            0.714 |            0.754 |              0.762 | False     |             |
| 2026-01 |         0.319 |         0.714 |            0.801 |            0.738 |              0.724 | False     |             |
| 2026-02 |         0.416 |         0.714 |            0.825 |            0.143 |              0.209 | True      | below_naive |
| 2026-03 |         0.23  |         0.714 |            0.754 |            0.258 |              0.242 | False     |             |
| 2026-04 |         0.373 |         0.714 |            0.746 |            0.574 |              0.398 | False     |             |
| 2026-05 |         0.537 |         0.714 |            0.775 |            0.789 |              0.742 | False     |             |
| 2026-06 |         0.356 |         0.714 |            0.79  |            0.744 |              0.746 | False     |             |
