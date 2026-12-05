"""Tests for src/config.py.

The config validators are our first line of defence against leaky experiments, so we test that
they actually reject bad settings - not just that a good file loads.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.config import DEFAULT_CONFIG_PATH, ROOT, Config, load_config


@pytest.fixture
def raw() -> dict:
    """The real config.yaml as a plain dict, so each test can break one thing."""
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())


def _write(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_real_config_loads():
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.seed == 42
    assert cfg.features.use_weather is False  # gated until the lecturer approves
    assert cfg.cv.embargo >= cfg.targets.horizon


def test_example_config_has_same_keys_as_real_config():
    # config.example.yaml documents the schema; it must not drift from the real file.
    example = load_config(ROOT / "config.example.yaml")
    real = load_config()
    assert example.model_dump().keys() == real.model_dump().keys()


def test_overlapping_splits_rejected(raw, tmp_path):
    bad = copy.deepcopy(raw)
    bad["splits"]["calib_start"] = "2025-05-01"  # starts before train_end -> overlap
    with pytest.raises(ValidationError, match="chronological"):
        load_config(_write(tmp_path, bad))


def test_embargo_shorter_than_horizon_rejected(raw, tmp_path):
    bad = copy.deepcopy(raw)
    bad["cv"]["embargo"] = bad["targets"]["horizon"] - 1
    with pytest.raises(ValidationError, match="embargo"):
        load_config(_write(tmp_path, bad))


def test_unknown_key_rejected(raw, tmp_path):
    bad = copy.deepcopy(raw)
    bad["targets"]["horizn"] = 5  # typo must not be silently ignored
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, bad))


@pytest.mark.parametrize("alpha", [0, 1, 1.5, -0.1])
def test_invalid_conformal_alpha_rejected(raw, tmp_path, alpha):
    bad = copy.deepcopy(raw)
    bad["conformal"]["alphas"] = [alpha]
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, bad))


def test_spike_threshold_must_exceed_one(raw, tmp_path):
    bad = copy.deepcopy(raw)
    bad["targets"]["spike_threshold"] = 0.9  # "spike" below the median makes no sense
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, bad))


def test_config_is_immutable():
    cfg = load_config()
    with pytest.raises(ValidationError):
        cfg.targets.horizon = 10  # runs must not mutate settings mid-pipeline


def test_path_resolves_relative_to_repo_root():
    cfg = load_config()
    assert cfg.path(cfg.data.raw_path) == ROOT / "data/raw/vegetables.srilanka.rda"
