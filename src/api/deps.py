"""Shared FastAPI dependencies: one Predictor (frozen artifacts) per process, loaded safely.

Loading imports heavy libraries and reads the model, which takes ~100 s on a 0.1-CPU free instance.
So the server opens its port at once, loads in a background thread, and answers 503 "starting"
(with Retry-After) until ready. Platforms treat that as "not ready yet", not "crashed", and the
dashboard shows a "waking up" message and retries by itself.
"""

from __future__ import annotations

import threading

from fastapi import HTTPException

from src.serving import Predictor

_lock = threading.Lock()
_state: dict = {"predictor": None, "warming": False}


def get_predictor() -> Predictor:
    """The Predictor, loaded once and thread-safely; blocks while another thread is loading it."""
    if _state["predictor"] is None:
        with _lock:
            if _state["predictor"] is None:
                _state["predictor"] = Predictor()
    _state["warming"] = False
    return _state["predictor"]


def warm_up() -> threading.Thread:
    """Start loading in the background; ``ready_predictor`` answers 503 until it finishes."""
    _state["warming"] = _state["predictor"] is None
    t = threading.Thread(target=get_predictor, name="warm-up", daemon=True)
    t.start()
    return t


def is_ready() -> bool:
    return _state["predictor"] is not None


def ready_predictor() -> Predictor:
    """Dependency for request handlers: 503 while warming up, otherwise the Predictor."""
    if _state["predictor"] is None and _state["warming"]:
        raise HTTPException(status_code=503, detail="starting", headers={"Retry-After": "5"})
    return get_predictor()
