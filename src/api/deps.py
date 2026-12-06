"""Shared FastAPI dependency: one Predictor (frozen artifacts) per process."""

from __future__ import annotations

from functools import lru_cache

from src.serving import Predictor


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor()
