"""ASGI gateway: open the port immediately, load the real app in the background, then hand over.

Why: importing the real app (FastAPI, interpret, scikit-learn, pandas) and loading the model takes
~4 s on a normal CPU but ~170 s on a 0.1-CPU free instance. uvicorn cannot open its port until the
app module has imported, and platforms may give up waiting for a port. This module imports only the
standard library, so the port opens at once. Until the real app is ready it answers:

  GET /          the small "waking up" page (it polls /health and reloads itself when ready)
  anything else  503 {"detail": "starting"} + Retry-After  (a readiness failure, not a crash)

If loading fails, it logs the traceback and keeps answering 500 so the platform marks the deploy
failed instead of routing traffic to a broken app.

Run: ``uvicorn src.api.gateway:app`` (the Docker image does). For development use
``uvicorn src.api.main:app --reload`` directly.
"""

from __future__ import annotations

import json
import threading
import traceback
from pathlib import Path

INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_state: dict = {"real": None, "error": None, "started": False}


def _load() -> None:
    try:
        from src.api.deps import get_predictor
        from src.api.main import app as real

        get_predictor()  # fully ready (model + features in memory) before taking traffic
        _state["real"] = real
    except BaseException as exc:  # noqa: BLE001 - must never die silently
        _state["error"] = exc
        traceback.print_exc()


def start_loading() -> None:
    if not _state["started"]:
        _state["started"] = True
        threading.Thread(target=_load, name="app-loader", daemon=True).start()


async def _respond(
    send, status: int, body: bytes, content_type: str, extra: list | None = None
) -> None:
    headers = [
        (b"content-type", content_type.encode()),
        (b"content-length", str(len(body)).encode()),
        (b"cache-control", b"no-store"),
        *(extra or []),
    ]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def _not_ready(scope, send) -> None:
    if _state["error"] is not None:
        body = json.dumps({"detail": f"startup failed: {type(_state['error']).__name__}"}).encode()
        await _respond(send, 500, body, "application/json")
    elif scope["path"] in ("/", "/index.html") and INDEX.exists():
        await _respond(send, 200, INDEX.read_bytes(), "text/html; charset=utf-8")
    else:
        body = json.dumps({"detail": "starting", "status": "starting"}).encode()
        await _respond(send, 503, body, "application/json", [(b"retry-after", b"5")])


async def app(scope, receive, send) -> None:
    if scope["type"] == "lifespan":
        while True:
            msg = await receive()
            if msg["type"] == "lifespan.startup":
                start_loading()
                await send({"type": "lifespan.startup.complete"})
            elif msg["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    elif _state["real"] is not None:
        await _state["real"](scope, receive, send)
    elif scope["type"] == "http":
        await _not_ready(scope, send)
    else:  # websocket etc.: not used by this app
        await send({"type": "websocket.close", "code": 1013})
