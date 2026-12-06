# 13 — 5-minute presentation script (about 560 words, ~4:30 at a normal pace)

Slides: `docs/Presentation_Slides.pdf` (7 slides). Open the live app in a tab *before* you start:
the free Render instance sleeps after 15 idle minutes and takes ~3 minutes to wake.

**Slide 1 — Title (0:10)**
"I built an early-warning tool for vegetable price spikes at Sri Lanka's Dambulla market. The app, code and data card are linked here."

**Slide 2 — Problem (0:40)**
"Dambulla is the hub of vegetable trade, so a sudden price jump hits farmers, traders and households. Prices move with weather, monsoons, festivals and shocks like Cyclone Ditwah. I define a spike as a price in five trading days that is more than 1.5 times its 20-day median. The tool gives a spike probability and a price forecast with an 80% range, one week ahead."

**Slide 3 — Dataset (0:40)**
"The data is Central Bank of Sri Lanka daily price reports, compiled by Talagala and colleagues at the University of Sri Jayewardenepura, under GPL-3. It is not my data, so I credit it in a data card and link to the original instead of republishing it. There are 129,000 rows over ten years; I model six local vegetables. I cleaned it onto a trading-day grid, built 33 candidate features (the final model uses 32, after the explainable model showed one jagged term to drop), and split chronologically with an embargo so nothing from the future leaks into training. The test block is used once."

**Slide 4 — Model (0:55)**
"The model is an Explainable Boosting Machine, which was not covered in lectures. It is a boosted ensemble of small trees, one feature at a time, so every prediction is an exact sum of feature contributions. That matters for an advisory tool. I tuned it with an eight-combination grid using walk-forward cross-validation on the training period, selecting by PR-AUC. I compared it with logistic regression, ridge, SVM, random forest and a naive baseline. Conformal prediction gives honest intervals."

**Slide 5 — Results (0:55)**
"On the untouched test block, EBM reaches PR-AUC 0.672. It clearly beats naive persistence at 0.640, and it is within 0.015 of the best baseline, the SVM at 0.695. So I do not claim it is more accurate; I claim it is comparable and fully explainable, and it catches the most spike episodes, 64%. For the price forecast the error is Rs. 58 per kg against 64.5 for naive, and the 80% interval covers about 80% with the adaptive version."

**Slide 6 — App (0:50)** — switch to the live app
"The app is deployed on Render with FastAPI and Docker. I pick a vegetable and date, and it shows the spike chance, the forecast and the range. The Explain page shows why, and lets me change inputs. Deploys only go out after CI passes, and nine smoke checks verify the live site."

**Slide 7 — Limits (0:30)**
"Limitations: the test period follows a cyclone so drift is strong, there are no weather features, and it is advisory only. Next steps are rainfall data, more vegetables and markets, and a live feed with scheduled retraining. Thank you."

## Likely questions
- *Why EBM and not LightGBM or CatBoost?* Same boosting idea, but additive per-feature terms keep it exactly explainable; I accept a small accuracy gap for that.
- *It did not beat the SVM. Why use it?* PR-AUC difference is within the bootstrap confidence interval (−0.056 to +0.026); it has the best event recall and explanations.
- *Is the data yours?* No; credited to the authors and CBSL, GPL-3, see `DATA_CARD.md`.
