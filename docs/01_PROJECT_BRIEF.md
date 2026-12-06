# 01 — Project Brief

## Title
**Explainable Early Warning of Vegetable Price Spikes at Dambulla Wholesale Market, Sri Lanka,
using Explainable Boosting Machines with Conformal Uncertainty**

## Problem
Sri Lankan vegetable prices swing sharply week to week. The Central Bank's daily price reports
routinely attribute jumps to "limited supply from Nuwara Eliya / Welimada / Jaffna …". Farmers sell
into crashes, traders and consumers absorb spikes, and policymakers react late. Post-harvest losses
(~19% of vegetables wasted annually) and weather shocks such as Cyclone Ditwah (Nov 2025) make this worse.

**Goal:** give a 1-week-ahead, *explainable* warning that a vegetable's wholesale price is about to spike,
together with a price forecast and an honest uncertainty interval.

## Users
- **Farmers** — when to harvest/sell.
- **Traders/wholesalers** — when to stock.
- **Policy analysts** — which drivers (season, festivals, cross-vegetable effects, weather) push spikes.

## Prediction tasks
1. **Classification — Spike warning:** will the price in `h` trading days (~1 week) exceed
   `spike_threshold × trailing median`? (implemented threshold 1.50, chosen on Train only; see `docs/03` and `reports/DECISIONS.md`)
2. **Regression — Price ratio forecast:** log of (price in `h` trading days / trailing median),
   converted back to Rs./kg for display, with a conformal prediction interval.

## Scope
- Market: **Dambulla, Wholesale** (primary). Pettah prices used only as features.
- Vegetables: **4–6 items**, chosen in task T2 by data completeness (candidates: Beans, Carrot,
  Tomato, Cabbage, Green Chilli, Snake gourd, Brinjal, Pumpkin). Imported items (e.g. imported potato)
  are excluded — their prices are driven by imports, not local supply.
- One **pooled** model across vegetables with `item` as a categorical feature (more data per model),
  evaluated per vegetable.
- Data window: 2016-08-01 → 2026-06-12 (most recent available). **No new records are fetched.**

## Assignment requirements → how we satisfy them

| Requirement (from brief) | Our answer |
|---|---|
| Local dataset | `vegetablesSriLanka` — daily Dambulla/Pettah wholesale & retail prices compiled from CBSL Daily Price Reports (Talagala et al., GPL-3) |
| Choose a model NOT covered in lectures | **Explainable Boosting Machine (EBM)** — a boosted Generalised Additive Model (GA²M). Lectures covered linear/logistic regression, SVM, trees, bagging, random forest only |
| Learn a new model | Report + viva section on GAMs, cyclic boosting, interaction detection (FAST), and conformal prediction (`docs/10`) |
| Train + all sorts of evaluation metrics | Walk-forward CV + held-out most-recent test period; classification, regression, probabilistic, interval and event metrics (`docs/05`) |
| Deploy (GitHub), design interfaces | Public GitHub repo; web dashboard deployed (Docker image on HF Spaces or similar); FastAPI service in Docker (`docs/07`, `docs/08`) |
| Full ML model running using MLOps (viva) | MLflow tracking, GitHub Actions CI + training pipeline with evaluation gate, Docker, Evidently drift report, `make all` reproducibility |
| Models improved with explainable features | Explanation-driven iteration: v1 → inspect EBM shape functions → fix features/constraints/interactions → v2 with measured gain (`docs/06`) |
| Explainable AI features | Global term importances, shape functions, pairwise interaction heatmaps, local per-prediction explanations, what-if analysis, SHAP comparison on RF baseline |
| 2 weeks | Day-by-day plan in `docs/09_TASKS.md` |

## Success criteria
- EBM classifier beats naive persistence and is competitive with (≥ or within ~0.02 PR-AUC of)
  the best lecture baseline on the test period, while being fully interpretable.
- Conformal intervals reach close to nominal coverage (e.g. 80% target → 75–85% observed) on test.
- Explanation-driven v2 improves at least one headline metric over v1, or demonstrably removes a
  spurious/unstable effect without loss.
- One command (`make all`) reproduces every number and figure in the report.
- UI shows forecast, interval, spike risk and a "why" explanation for any selected vegetable/date in the test period.

## Out of scope
Live data feeds, scraping, retail price forecasting, other markets, any neural network, mobile apps.
