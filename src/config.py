"""Typed loader for ``config.yaml`` - the single source of truth for every tunable.

Why a typed config instead of a plain dict?
- Typos fail loudly: ``cfg.targets.horizn`` is an AttributeError, ``cfg["targets"]["horizn"]``
  in a dict would only fail when that line finally runs (maybe hours into training).
- Values are validated once, at load time (e.g. "train must end before calibration starts").
  A wrong config should never silently produce a leaky experiment.
- Unknown keys are rejected (``extra="forbid"``), so a misspelt key in YAML is caught too.

Usage::

    from src.config import load_config
    cfg = load_config()            # reads <repo>/config.yaml
    cfg.targets.horizon            # -> 5
"""

from __future__ import annotations

from datetime import date
from itertools import pairwise
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"


class _Section(BaseModel):
    """Base class: forbid unknown keys and make configs immutable after loading."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Section):
    raw_path: Path
    market_target: str
    type_target: str
    items: list[str] = Field(default_factory=list)
    candidate_items: list[str]
    coverage_start: date
    min_coverage: float = Field(ge=0, le=1)
    max_items: int = Field(gt=0)
    max_ffill_days: int = Field(ge=0)
    outlier_factor: float = Field(gt=1)


class SplitsConfig(_Section):
    train_start: date
    train_end: date
    calib_start: date
    calib_end: date
    test_start: date
    test_end: date

    @model_validator(mode="after")
    def _chronological(self) -> SplitsConfig:
        # Train -> Calibration -> Test must be strictly ordered and non-overlapping.
        # Overlap would let a model be evaluated on days it was trained on.
        order = [
            self.train_start,
            self.train_end,
            self.calib_start,
            self.calib_end,
            self.test_start,
            self.test_end,
        ]
        if any(a >= b for a, b in pairwise(order)):
            raise ValueError(
                "splits must be strictly chronological: "
                "train_start < train_end < calib_start < calib_end < test_start < test_end"
            )
        return self


class TargetsConfig(_Section):
    horizon: int = Field(gt=0)
    baseline_window: int = Field(gt=0)
    min_periods: int = Field(gt=0)
    spike_threshold: float = Field(gt=1.0)
    threshold_candidates: list[float]
    spike_rate_range: tuple[float, float]

    @model_validator(mode="after")
    def _window(self) -> TargetsConfig:
        if self.min_periods > self.baseline_window:
            raise ValueError("min_periods cannot exceed baseline_window")
        if self.spike_threshold not in self.threshold_candidates:
            raise ValueError("spike_threshold must be one of threshold_candidates")
        return self


class CalendarConfig(_Section):
    new_year_window: tuple[str, str]
    xmas_window: tuple[str, str]
    festival_half_width_days: int = Field(ge=0)


class FeaturesConfig(_Section):
    use_weather: bool = False
    weather_path: Path
    price_lags: list[int]
    return_windows: list[int]
    vol_windows: list[int]
    upcountry_items: list[str]
    rolling_min_frac: float = Field(gt=0, le=1)
    calendar: CalendarConfig
    ditwah_window: tuple[date, date]


class CVConfig(_Section):
    n_folds: int = Field(ge=2)
    fold_months: int = Field(gt=0)
    embargo: int = Field(ge=0)


class BaselinesConfig(_Section):
    logistic_C: list[float]
    ridge_alpha: list[float]
    svm_C: list[float]
    svr_epsilon: float = Field(ge=0)
    rf_n_estimators: int = Field(gt=0)
    rf_max_depth: list[int | None]
    rf_min_samples_leaf: int = Field(gt=0)
    cv_threshold: float = Field(gt=0, lt=1)


class EBMConfig(_Section):
    interactions: int = Field(ge=0)
    max_bins: int = Field(gt=1)
    learning_rate: float = Field(gt=0, le=1)
    max_rounds: int = Field(gt=0)
    early_stopping_rounds: int = Field(ge=0)
    min_samples_leaf: int = Field(gt=0)
    outer_bags: int = Field(gt=0)
    inner_bags: int = Field(ge=0)
    random_state: int
    use_sample_weight: bool = True
    tune_grid: dict[str, list[float | int]]
    tune_outer_bags: int = Field(gt=0)
    exclude_features: list[str] = Field(default_factory=list)
    monotone_clf: dict[str, int] = Field(default_factory=dict)


class ConformalConfig(_Section):
    alphas: list[float]
    adaptive_gamma: float = Field(gt=0)

    @model_validator(mode="after")
    def _alphas(self) -> ConformalConfig:
        if not all(0 < a < 1 for a in self.alphas):
            raise ValueError("every conformal alpha must be in (0, 1)")
        return self


class RiskBands(_Section):
    low: float = Field(ge=0, le=1)
    high: float = Field(ge=0, le=1)


class UIConfig(_Section):
    risk_bands: RiskBands


class GateConfig(_Section):
    min_prauc_gain_over_naive: float
    max_mase: float = Field(gt=0)
    min_calib_coverage_80: float = Field(ge=0, le=1)


class OutlookConfig(_Section):
    year: int = Field(ge=2000)
    window_days: int = Field(ge=1, le=60)
    n_states: int = Field(ge=10)
    watch_ratio: float = Field(gt=1.0)


class MonitoringConfig(_Section):
    drift_quantile: float = Field(gt=0, lt=1)
    coverage_drop: float = Field(ge=0, le=1)
    pr_auc_margin: float = Field(ge=0)


class MLflowConfig(_Section):
    tracking_uri: str
    experiment_cv: str
    experiment_final: str


class Config(_Section):
    seed: int
    model_version: str
    data: DataConfig
    splits: SplitsConfig
    targets: TargetsConfig
    features: FeaturesConfig
    cv: CVConfig
    baselines: BaselinesConfig
    ebm: EBMConfig
    conformal: ConformalConfig
    ui: UIConfig
    gate: GateConfig
    outlook: OutlookConfig
    monitoring: MonitoringConfig
    mlflow: MLflowConfig

    @model_validator(mode="after")
    def _embargo_covers_horizon(self) -> Config:
        # A label at day t looks h trading days ahead. If the gap between two blocks is
        # shorter than h, the last training labels "see" prices inside the next block
        # -> leakage. So the embargo must be at least the horizon.
        if self.cv.embargo < self.targets.horizon:
            raise ValueError(
                f"cv.embargo ({self.cv.embargo}) must be >= targets.horizon "
                f"({self.targets.horizon}) to prevent label leakage across folds"
            )
        return self

    def path(self, relative: Path | str) -> Path:
        """Resolve a repo-relative path from the config against the repo root."""
        p = Path(relative)
        return p if p.is_absolute() else ROOT / p


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Read a YAML file and return a validated, immutable :class:`Config`.

    Raises ``FileNotFoundError`` if the file is missing and
    ``pydantic.ValidationError`` if any value is invalid.
    """
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config.model_validate(raw)
