# Model card - Dambulla vegetable price spike early warning

Model version **v2** · git `a7eb373` · data SHA-256 `848eac65102e…`

## Intended use
- 1-week-ahead (5 trading days) warning that a vegetable's Dambulla wholesale price will exceed 1.50 × its trailing 20-day median, plus a price forecast with conformal intervals.
- Users: farmers (harvest/sale timing), traders (stocking), policy analysts (drivers of spikes).
- **Advisory only.** Not for automated trading or price setting.

## Model
- Explainable Boosting Machine (`interpret`): classifier (spike) + regressor (log price ratio).
- Features: 32 (own-price dynamics, Pettah/retail spreads, cross-vegetable baskets, Sri Lankan holiday/Poya/festival/season calendar, item). No weather.
- Tuned by walk-forward CV on Train; decision threshold 0.293 chosen as max F1 on walk-forward out-of-fold predictions (Train); split-conformal intervals calibrated on Calibration.

## Data
- `vegetablesSriLanka` (Talagala, Jayarathne & Talagala, GPL-3) from CBSL Daily Price Reports; items: Brinjal, Tomato, Cabbage, Beans, Pumpkin, Carrot.
- Train 2016-08-01 → 2025-05-31, Calibration 2025-06-01 → 2025-11-30, Test 2025-12-01 → 2026-06-12 (chronological, 5-day embargo).

## Test results (evaluated once)

| | EBM | best baseline | naive persistence |
|---|---|---|---|
| Spike PR-AUC | 0.672 | 0.687 (random_forest) | 0.640 |
| Spike ROC-AUC | 0.885 | 0.890 | 0.848 |
| F1 / recall @ frozen threshold | 0.639 / 0.753 | 0.662 / 0.795 | 0.559 / 0.500 |
| Event recall (spike episodes warned) | 0.64 | 0.57 | 0.36 |
| Price MAE (Rs./kg) | 58.3 | 58.5 (ridge) | 64.5 |
| MASE vs persistence | 0.922 | 0.909 | 1.000 |

- EBM − best baseline PR-AUC: -0.015, 95% block-bootstrap CI [-0.056, 0.026].
- Conformal coverage (target 80% / 90%): static 0.78 / 0.89; adaptive (ACI) 0.80 / 0.90.
- Evaluation gate (CV): PASSED.

## How to read the explanations
- The EBM's prediction is exactly intercept + sum of term contributions (log-odds for the spike model, log price ratio for the forecast). Positive = pushes risk/price up.
- Shape functions show each feature's learned effect over its range, with bagging error bands; wide bands = less certain.
- SHAP values for the random-forest baseline are post-hoc approximations, shown for comparison only.

## Known limitations
- No weather features (gated pending lecturer approval); supply shocks are seen only through prices.
- Nominal prices; market closures leave gaps (≤2 days forward-filled, longer gaps left missing).
- Distribution shift: Test follows Cyclone Ditwah (Nov 2025); spike rate differs strongly between Train/Calibration/Test. Drifted features Train → Test: 23 of 32 (data-driven features: 83%).
- The decision threshold comes from out-of-fold predictions on Train (the calm Calibration period, ~46 spikes, was rejected as too noisy); the Calibration-optimal value is kept only as a sensitivity check.
- One data-entry outlier fix uses the next day's price (mild look-ahead in cleaning only).
- No new data is fetched: retraining is demonstrated (simulated), not live.

## Ethical considerations
- False alarms could push farmers to harvest early or traders to over-stock; missed spikes leave consumers exposed. Warnings should be combined with local knowledge.
- Data are public market aggregates; no personal data are used.
