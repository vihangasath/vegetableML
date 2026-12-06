# 12 — Deploying to Render (free plan)

One Docker web service runs the dashboard **and** the API from the same image you test locally.
Config lives in [`render.yaml`](../render.yaml) (validated against Render's own schema in CI-style checks).

## What you get
- `https://<service>.onrender.com` — the dashboard at `/`, API docs at `/docs`, health at `/health`.
- HTTPS and the URL are automatic. No secrets are needed: the app only reads files baked into the image.
- A new commit deploys **only after its GitHub checks (CI) pass** (`autoDeployTrigger: checksPass`).
- After each deploy, GitHub waits until Render serves *that exact commit* and smoke-tests it
  (`.github/workflows/deploy-verify.yml`, `python -m src.smoke_test`).
- A ping every 10 minutes (`uptime.yml`) keeps the free instance awake and flags downtime.

## One-time setup (about 15 minutes, mostly waiting)
1. Create a Render account (render.com) and **connect GitHub**: Dashboard → *New +* → *Blueprint* →
   *Connect GitHub* → allow access to the `vegetableML` repo.
2. Pick the repo and branch `main`. Render reads `render.yaml`, shows one service
   `spike-watch` (Docker, Free, Singapore) → **Apply**.
3. Wait for the first build (~10–15 min). Then wait ~3 more minutes for the model to load on the free
   CPU; `/health` returns **503 "starting"** until then and the page shows a "waking up" message.
4. Copy the service URL (top of the service page) and add it to GitHub:
   repo → *Settings* → *Secrets and variables* → *Actions* → *Variables* → **New repository variable**
   `RENDER_URL` = `https://spike-watch.onrender.com` (use your real URL, no trailing slash).
5. GitHub → *Actions* → **Verify deploy** → *Run workflow*. Green = the live site is healthy and is
   serving the latest commit.

## Day to day
```text
git push main ──► CI (lint + 106 tests) ──pass──► Render builds image ──► new instance becomes healthy
                                                         │                      │
                                                    (fail = no deploy)    Verify deploy: waits for the commit
                                                                           on /health, runs 9 smoke checks
```
- **Update the model or data:** run the pipeline (`make all`), commit `models/` and `reports/`, push.
  The same flow deploys it. `/health` shows `model_version`, `data_sha256` and `deploy_commit`.
- **Roll back:** Render → the service → *Events* → pick the previous deploy → *Rollback*. (Or
  `git revert` and push.) The old image is reused, nothing is rebuilt.
- **Logs:** Render → the service → *Logs*. A failed model load is logged with its traceback and keeps
  `/health` failing, so Render never routes traffic to a broken app.

## Free-plan limits (measured on a simulated 512 MB / 0.1 CPU instance)
| | |
|---|---|
| Memory | ~180–250 MiB of 512 MiB |
| Port opens | ~30 s after start (the gateway answers immediately) |
| Fully ready | ~3 min (importing scikit-learn / interpret on 0.1 CPU) |
| Sleeps | after 15 min without traffic — the 10-minute ping prevents it |
| Hours | 750 free instance hours a month; one always-on service uses ~744 |
| Disk | ephemeral — fine, the app is read-only |

If the ping workflow is paused (GitHub disables scheduled workflows after 60 days without repo activity),
the first visitor after 15 idle minutes waits ~3 minutes while the page says the server is waking up.

## Standards this follows
Reproducible image (pinned serving requirements, one Dockerfile for local + prod) · config in git ·
deploy gated on CI · immutable build per commit · health/readiness endpoint · post-deploy verification
against the deployed commit · rollback to a previous build · non-root container · logs and uptime checks ·
data fingerprint and model version exposed at `/health` · no secrets in the repo.
