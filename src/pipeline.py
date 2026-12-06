"""End-to-end pipeline orchestrator.

Each step reads its inputs from files and writes its outputs to files (data/, models/, reports/),
so any step can be rerun on its own. The Makefile targets just call this module, e.g.

    python -m src.pipeline --steps data
    python -m src.pipeline --steps all

"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from src.config import Config, load_config


def _data(cfg: Config) -> None:
    # Imported inside the step so `--steps drift` doesn't pay for loading data libraries.
    from src.data import clean, load, profile
    from src.features import targets

    load.run(cfg)
    profile.run(cfg)
    clean.run(cfg)
    targets.run(cfg)  # spike-rate table used to choose the threshold


def _features(cfg: Config) -> None:
    from src.features import build

    build.run(cfg)


def _train(cfg: Config) -> None:
    from src.models import train

    train.run(cfg)


def _evaluate(cfg: Config) -> None:
    from src.evaluation import report

    report.run(cfg)


def _explain(cfg: Config) -> None:
    from src import seasonal
    from src.explain import ebm_explain, shap_rf

    ebm_explain.run(cfg)
    shap_rf.run(cfg)
    seasonal.run(cfg)  # seasonal outlook for the configured future year


def _drift(cfg: Config) -> None:
    from src.evaluation import model_card
    from src.monitoring import drift

    drift.run(cfg)
    model_card.run(cfg)  # needs drift summary + metrics


def _gate(cfg: Config) -> None:
    """Fail (exit 1) if the evaluation gate in reports/metrics.json did not pass."""
    import json

    gate = json.loads(cfg.path("reports/metrics.json").read_text())["gate"]
    for name, check in gate.items():
        if name != "passed":
            print(f"[gate] {name}: {'PASS' if check['pass'] else 'FAIL'} {check}")
    if not gate["passed"]:
        raise SystemExit("[gate] evaluation gate FAILED")


# Order matters: "all" runs them top to bottom.
STEPS: dict[str, Callable[[Config], None]] = {
    "data": _data,
    "features": _features,
    "train": _train,
    "evaluate": _evaluate,
    "explain": _explain,
    "drift": _drift,
    "gate": _gate,
}


def run(steps: list[str], cfg: Config) -> None:
    """Run the named steps in pipeline order."""
    selected = list(STEPS) if steps == ["all"] else steps
    for name in STEPS:
        if name in selected:
            print(f"[pipeline] step: {name}")
            STEPS[name](cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["all"],
        choices=["all", *STEPS],
        help="which steps to run (default: all)",
    )
    parser.add_argument("--config", default=None, help="path to config.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config) if args.config else load_config()
    try:
        run(args.steps, cfg)
    except NotImplementedError as exc:
        print(f"[pipeline] not ready yet: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
