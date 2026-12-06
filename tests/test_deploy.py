"""Deployment readiness: Render blueprint, container hygiene, compression/caching, smoke test."""

from __future__ import annotations

import pytest
import yaml

from src.config import ROOT
from src.smoke_test import run, wait_for_commit

ARTIFACTS = [
    "models/ebm_clf.pkl",
    "models/metadata.json",
    "models/serving_features.parquet",
    "reports/metrics.json",
    "reports/seasonal_outlook.json",
]
needs_artifacts = pytest.mark.skipif(
    not all((ROOT / a).exists() for a in ARTIFACTS), reason="run `make all` first"
)


def test_render_blueprint_is_a_free_docker_web_service_gated_on_ci():
    svc = yaml.safe_load((ROOT / "render.yaml").read_text())["services"][0]
    assert svc["type"] == "web" and svc["runtime"] == "docker" and svc["plan"] == "free"
    assert svc["healthCheckPath"] == "/health"
    assert svc["autoDeployTrigger"] == "checksPass"  # never deploy a commit whose CI failed
    assert (ROOT / svc["dockerfilePath"]).exists()


def test_dockerfile_is_production_hygienic():
    d = (ROOT / "Dockerfile").read_text()
    assert "USER app" in d  # not root
    assert "${PORT}" in d  # honours the platform's port
    assert "--reload" not in d
    assert "HEALTHCHECK" in d


def test_dockerignore_keeps_training_artifacts_out_of_the_image():
    ignore = (ROOT / ".dockerignore").read_text()
    for needle in ("mlruns", "mlflow.db", "data/processed", "models/baselines", ".venv"):
        assert needle in ignore


def test_workflows_are_valid_yaml_and_skip_cleanly_without_a_url():
    for name in ("deploy-verify.yml", "uptime.yml"):
        wf = yaml.safe_load((ROOT / ".github/workflows" / name).read_text())
        assert wf["jobs"], name
        assert "RENDER_URL" in (ROOT / ".github/workflows" / name).read_text()


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.api.main import app

    return TestClient(app)


@needs_artifacts
def test_large_assets_are_gzipped_and_cache_policy_is_sane(client):
    r = client.get("/static/vendor/plotly.min.js", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200 and r.headers["content-encoding"] == "gzip"
    assert "max-age" in r.headers["cache-control"]  # vendored library: cacheable
    assert (
        client.get("/static/js/main.js").headers["cache-control"] == "no-cache"
    )  # app code: revalidate
    assert (
        "cache-control" not in client.get("/health").headers
        or "max-age" not in client.get("/health").headers["cache-control"]
    )


@needs_artifacts
def test_health_reports_the_deployed_commit(client, monkeypatch):
    monkeypatch.setenv("RENDER_GIT_COMMIT", "abc1234deadbeef")
    h = client.get("/health").json()
    assert h["deploy_commit"] == "abc1234deadbeef" and h["status"] == "ok"
    monkeypatch.delenv("RENDER_GIT_COMMIT")
    monkeypatch.delenv("DEPLOY_COMMIT", raising=False)
    assert client.get("/health").json()["deploy_commit"] is None


def _fetch_via(client):
    def fetch(path, method="GET", body=None, headers=None):
        r = client.request(method, path, json=body, headers=headers)
        return r.status_code, {k.lower(): v for k, v in r.headers.items()}, r.content

    return fetch


@needs_artifacts
def test_smoke_test_passes_against_the_real_app(client):
    results = run(_fetch_via(client))
    failed = [f"{c.name}: {c.detail}" for c in results if not c.ok]
    assert not failed, failed
    assert len(results) >= 9


@needs_artifacts
def test_smoke_test_catches_a_wrong_deploy_commit(client, monkeypatch):
    monkeypatch.setenv("RENDER_GIT_COMMIT", "old0000")
    results = {c.name: c for c in run(_fetch_via(client), expect_commit="new1111")}
    assert not results["health + version"].ok and "old0000" in results["health + version"].detail


def test_smoke_test_reports_failures_instead_of_crashing():
    def broken(path, method="GET", body=None, headers=None):
        return 500, {}, b"boom"

    results = run(broken)
    assert not any(c.ok for c in results) and len(results) >= 9  # every check reported, none raised


def test_wait_for_commit_times_out_when_the_old_version_keeps_running():
    def old(path, method="GET", body=None, headers=None):
        return 200, {}, b'{"deploy_commit": "old"}'

    c = wait_for_commit(old, "new", timeout_s=1, interval_s=1)
    assert not c.ok and "still not serving" in c.detail


# ---------------------------------------------------------------- cold start behaviour


@needs_artifacts
def test_requests_get_503_starting_while_the_model_loads_then_succeed(monkeypatch):
    """A slow free instance must answer 'not ready' (retryable), never hang or crash."""
    from fastapi.testclient import TestClient

    from src.api import deps
    from src.api.main import app

    monkeypatch.setitem(deps._state, "predictor", None)  # pretend we just booted
    monkeypatch.setitem(deps._state, "warming", True)  # ...and the background load is running
    c = TestClient(app)
    r = c.get("/health")
    assert (
        r.status_code == 503
        and r.json()["detail"] == "starting"
        and r.headers["retry-after"] == "5"
    )
    assert c.get("/api/context").status_code == 503  # dashboard data also says "try again"
    assert c.get("/").status_code == 200  # the page itself is served instantly
    assert c.get("/static/js/main.js").status_code == 200

    deps.get_predictor()  # the background thread finishing
    assert c.get("/health").status_code == 200


@needs_artifacts
def test_concurrent_first_requests_load_the_model_only_once(monkeypatch):
    import threading

    from src.api import deps

    monkeypatch.setitem(deps._state, "predictor", None)
    seen = []
    threads = [
        threading.Thread(target=lambda: seen.append(id(deps.get_predictor()))) for _ in range(6)
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(set(seen)) == 1  # one shared Predictor, not six copies in memory


def test_serving_path_does_not_import_matplotlib():
    """matplotlib is slow to import on a 0.1-CPU instance and is only needed for report figures."""
    import subprocess
    import sys

    code = "import sys, src.api.main; print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert out.stdout.strip() == "False", out.stderr[-300:]


# ---------------------------------------------------------------- gateway (cold start)


def _call(app, path, method="GET"):
    """Minimal ASGI client: returns (status, headers dict, body bytes)."""
    import asyncio

    out = {}

    async def run():
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            sent.append(msg)

        await app(
            {"type": "http", "method": method, "path": path, "headers": [], "query_string": b""},
            receive,
            send,
        )
        out["start"], out["body"] = sent[0], b"".join(m.get("body", b"") for m in sent[1:])

    asyncio.run(run())
    return (
        out["start"]["status"],
        {k.decode(): v.decode() for k, v in out["start"]["headers"]},
        out["body"],
    )


def test_gateway_answers_instantly_before_the_real_app_is_loaded(monkeypatch):
    from src.api import gateway

    monkeypatch.setitem(gateway._state, "real", None)
    monkeypatch.setitem(gateway._state, "error", None)
    s, h, b = _call(gateway.app, "/")
    assert s == 200 and b"Spike Watch" in b and "waitThenReload" in b.decode()  # the waking-up page
    s, h, b = _call(gateway.app, "/health")
    assert s == 503 and h["retry-after"] == "5" and json_detail(b) == "starting"
    assert _call(gateway.app, "/api/context")[0] == 503


def json_detail(body: bytes):
    import json

    return json.loads(body)["detail"]


def test_gateway_reports_a_failed_load_as_500_not_as_healthy(monkeypatch):
    from src.api import gateway

    monkeypatch.setitem(gateway._state, "real", None)
    monkeypatch.setitem(gateway._state, "error", RuntimeError("model file missing"))
    s, _, b = _call(gateway.app, "/health")
    assert s == 500 and "RuntimeError" in json_detail(b)  # the platform sees a failing deploy


def test_gateway_hands_over_to_the_real_app_when_ready(monkeypatch):
    from src.api import gateway

    async def real(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"real app"})

    monkeypatch.setitem(gateway._state, "real", real)
    assert _call(gateway.app, "/anything")[2] == b"real app"


def test_gateway_imports_only_the_standard_library():
    """The point of the gateway: opening the port must not wait for heavy imports."""
    import subprocess
    import sys

    code = (
        "import sys; import src.api.gateway as g; "
        "heavy = [m for m in ('fastapi', 'pandas', 'sklearn', 'interpret', 'numpy') "
        "if m in sys.modules]; print(heavy)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr[-300:]


@needs_artifacts
def test_gateway_end_to_end_becomes_healthy_and_serves_the_real_app():
    import time

    from fastapi.testclient import TestClient

    from src.api import gateway

    gateway._state.update(real=None, error=None, started=False)
    with TestClient(gateway.app) as c:  # entering runs the ASGI lifespan -> starts the loader
        deadline = time.time() + 120
        while time.time() < deadline and c.get("/health").status_code != 200:
            time.sleep(0.5)
        assert c.get("/health").status_code == 200
        assert c.get("/api/context").json()["items"]
        assert "Spike Watch" in c.get("/").text
