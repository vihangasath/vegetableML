"""Post-deploy smoke test: is the deployed service the version we just shipped, and does it work?

    python -m src.smoke_test https://spike-watch.onrender.com --commit <git sha> --wait 1200

Standard-library only, so it runs on a bare CI runner. Steps:
1. (optional) wait until ``/health`` reports the expected ``deploy_commit`` - i.e. the platform
   finished rolling out the commit we pushed - tolerating the slow cold start of a free instance;
2. run end-to-end checks: the page, health + data fingerprint, a real prediction, the seasonal
   outlook, model-quality gate, compression and error handling.
Exit code 1 if anything fails, so a failing deploy turns the GitHub check red.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

Fetch = Callable[..., tuple[int, dict, bytes]]  # (path, method="GET", body=None, headers=None)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


def make_fetch(base: str, timeout: float = 90) -> Fetch:
    """urllib-based fetch against ``base`` (no redirects surprises, no auto-decompression)."""

    def fetch(path, method="GET", body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        h = {
            "Accept-Encoding": "identity",
            "User-Agent": "spike-watch-smoke-test",
            **(headers or {}),
        }
        if data:
            h["Content-Type"] = "application/json"
        req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - URL is operator-supplied
                return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
        except urllib.error.HTTPError as e:
            return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()

    return fetch


def _json(resp) -> dict | list:
    return json.loads(resp[2])


def wait_for_commit(fetch: Fetch, commit: str, timeout_s: int, interval_s: int = 20) -> Check:
    """Poll /health until the running service reports ``commit`` (rollout finished)."""
    start, last = time.time(), "no response yet"
    while time.time() - start < timeout_s:
        try:
            status, _, body = fetch("/health")
            if status == 200:
                running = json.loads(body).get("deploy_commit")
                last = f"running {str(running)[:7]}"
                if running == commit:
                    return Check(
                        "rollout finished",
                        True,
                        f"serving {commit[:7]} after {int(time.time() - start)}s",
                    )
            else:
                last = f"HTTP {status}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError) as exc:
            last = f"{type(exc).__name__}"
        time.sleep(interval_s)
    return Check(
        "rollout finished", False, f"still not serving {commit[:7]} after {timeout_s}s ({last})"
    )


def run(fetch: Fetch, expect_commit: str | None = None) -> list[Check]:
    checks: list[Check] = []

    def check(name: str, fn: Callable[[], str]) -> None:
        try:
            checks.append(Check(name, True, fn()))
        except Exception as exc:  # noqa: BLE001 - a smoke test reports every failure, never crashes
            checks.append(Check(name, False, f"{type(exc).__name__}: {exc}"))

    state: dict = {}

    def page():
        s, _, b = fetch("/")
        assert s == 200 and b"Spike Watch" in b, f"HTTP {s}"
        return "dashboard served"

    def health():
        s, _, b = fetch("/health")
        h = json.loads(b)
        assert s == 200 and h["status"] == "ok", f"HTTP {s}"
        assert len(h["data_sha256"]) == 64, "no data fingerprint"
        if expect_commit:
            assert h.get("deploy_commit") == expect_commit, f"running {h.get('deploy_commit')}"
        code = str(h.get("deploy_commit"))[:7]
        return f"model {h['model_version']}, data {h['data_sha256'][:8]}, code {code}"

    def context():
        c = _json(fetch("/api/context"))
        assert len(c["items"]) >= 4 and c["latest_date"], "context incomplete"
        state["ctx"] = c
        return f"{len(c['items'])} vegetables, latest prices {c['latest_date']}"

    def outlook():
        o = _json(fetch(f"/api/outlook?date={state['ctx']['latest_date']}"))
        probs = [r["spike_probability"] for r in o["rows"]]
        assert len(probs) >= 4 and all(0 <= p <= 1 for p in probs), "bad probabilities"
        return f"market board OK, highest risk {o['rows'][0]['item']} {probs[0]:.0%}"

    def predict():
        item, day = state["ctx"]["items"][0]["name"], state["ctx"]["latest_date"]
        s, _, b = fetch("/predict", "POST", {"item": item, "date": day})
        p = json.loads(b)
        assert s == 200, f"HTTP {s}"
        assert (
            p["interval_90"][0]
            <= p["interval_80"][0]
            <= p["price_forecast"]
            <= p["interval_80"][1]
            <= p["interval_90"][1]
        ), "intervals not nested"
        chance, price = p["spike_probability"], p["price_forecast"]
        return f"{item}: {chance:.0%} spike chance, forecast Rs. {price:.0f}"

    def seasonal():
        o = _json(fetch("/api/seasonal"))
        assert int(o["year"]) > int(state["ctx"]["latest_date"][:4]) and len(o["items"]) >= 4
        return f"{o['year']} outlook for {len(o['items'])} vegetables"

    def quality():
        p = _json(fetch("/api/performance"))
        assert p["gate"]["passed"] is True, "release gate not passed"
        pr = p["classification"]["ebm_clf"]["pr_auc"]
        assert 0.3 < pr < 1, f"implausible PR-AUC {pr}"
        return f"gate passed, test PR-AUC {pr:.3f}"

    def compression():
        s, h, _ = fetch("/static/vendor/plotly.min.js", headers={"Accept-Encoding": "gzip"})
        assert s == 200 and h.get("content-encoding") == "gzip", (
            f"HTTP {s}, encoding {h.get('content-encoding')}"
        )
        return "large assets are gzip-compressed"

    def errors():
        s, _, _ = fetch("/api/outlook?date=2026-01-04")  # a Sunday: no market
        assert s == 422, f"expected 422, got {s}"
        return "bad input is rejected with 422, not a crash"

    for name, fn in [
        ("page", page),
        ("health + version", health),
        ("context", context),
        ("market outlook", outlook),
        ("prediction", predict),
        ("seasonal outlook", seasonal),
        ("model quality", quality),
        ("compression", compression),
        ("error handling", errors),
    ]:
        if name not in ("page", "health + version", "context") and "ctx" not in state:
            checks.append(Check(name, False, "skipped: context unavailable"))
            continue
        check(name, fn)
    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url")
    ap.add_argument("--commit", help="expected deployed git commit (waits for the rollout)")
    ap.add_argument("--wait", type=int, default=0, help="seconds to wait for --commit to be live")
    a = ap.parse_args(argv)
    fetch = make_fetch(a.url)
    results: list[Check] = []
    if a.commit and a.wait:
        results.append(wait_for_commit(fetch, a.commit, a.wait))
        if not results[0].ok:
            _print(results)
            return 1
    results += run(fetch, a.commit)
    _print(results)
    return 0 if all(c.ok for c in results) else 1


def _print(results: list[Check]) -> None:
    for c in results:
        print(f"{'PASS' if c.ok else 'FAIL'}  {c.name:18s} {c.detail}")
    bad = [c for c in results if not c.ok]
    print(f"\n{len(results) - len(bad)}/{len(results)} checks passed")
    if bad:
        print("smoke test FAILED", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
