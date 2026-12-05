# Vegetable Price Spike Early Warning — Dambulla, Sri Lanka

1-week-ahead, explainable warnings of wholesale vegetable price spikes using an
**Explainable Boosting Machine (EBM)** with **conformal** uncertainty intervals.

> Work in progress — see `docs/09_TASKS.md` for the plan. Full README written in task T13.

## Quickstart

```bash
make venv     # create .venv (Python 3.11)
make setup    # install dependencies
make test     # run unit tests
make help     # list every command
```

## Data credit

Prices from the `vegetablesSriLanka` dataset (Talagala, Jayarathne & Talagala; GPL-3), compiled from
Central Bank of Sri Lanka Daily Price Reports. See `data/raw/SOURCE.md`.
