"""MLflow helpers: one place that knows where runs go and what every run is tagged with.

Every run is tagged with the git commit and the raw-data SHA-256, so any number in the report
can be traced back to the exact code + data that produced it.
"""

from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

from src.config import ROOT, Config

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def data_sha256(cfg: Config) -> str:
    from src.data.load import expected_sha256

    return expected_sha256(cfg.path(cfg.data.raw_path).parent / "SOURCE.md")


def tracking_uri(cfg: Config) -> str:
    uri = cfg.mlflow.tracking_uri
    if "://" in uri:
        return uri
    return f"sqlite:///{cfg.path(uri)}"


def setup(cfg: Config, experiment: str) -> None:
    mlflow.set_tracking_uri(tracking_uri(cfg))
    mlflow.set_experiment(experiment)


def base_tags(cfg: Config) -> dict[str, str]:
    return {
        "git_commit": git_commit(),
        "data_sha256": data_sha256(cfg),
        "use_weather": str(cfg.features.use_weather),
        "spike_threshold": str(cfg.targets.spike_threshold),
        "horizon": str(cfg.targets.horizon),
    }


@contextmanager
def run(
    cfg: Config, experiment: str, name: str, params: dict | None = None, tags: dict | None = None
):
    """Context manager: start an MLflow run with standard tags, yield the mlflow module."""
    setup(cfg, experiment)
    with mlflow.start_run(run_name=name):
        mlflow.set_tags(base_tags(cfg) | (tags or {}))
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        yield mlflow


def log_artifacts(paths: list[Path]) -> None:
    for p in paths:
        if Path(p).exists():
            mlflow.log_artifact(str(p))
