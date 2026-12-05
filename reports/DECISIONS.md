# Decisions log

One entry per non-obvious choice: date, decision, reason. Cited in the report and viva.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-06 | Config is validated with pydantic (typed, frozen, unknown keys rejected) | Typos and leaky settings (overlapping splits, embargo < horizon) fail at load time instead of silently corrupting results |
| 2026-12-06 | `requirements.txt` uses lower bounds until the first full green run, then exact pins | Lets us pick up current `interpret`/`mapie`/`evidently` APIs while building, then freeze for reproducibility |
| 2026-12-06 | Cap `pandas<3` | `evidently 0.7.23` fails to import on pandas 3.x (it imports a removed pandas internal). Found on first install; using pandas 2.3.3 |
