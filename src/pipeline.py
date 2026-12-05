"""End-to-end pipeline orchestrator.

Each step reads its inputs from files and writes its outputs to files (data/, models/, reports/),
so any step can be rerun on its own. The Makefile targets just call this module, e.g.

    python -m src.pipeline --steps data
    python -m src.pipeline --steps all

Steps are filled in task by task (see docs/09_TASKS.md); until then they say which task owns them.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from src.config import Config, load_config


def _todo(task: str) -> Callable[[Config], None]:
    def step(cfg: Config) -> None:
        raise NotImplementedError(f"this step is implemented in task {task}")

    return step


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


# Order matters: "all" runs them top to bottom.
STEPS: dict[str, Callable[[Config], None]] = {
    "data": _data,
    "features": _features,
    "train": _todo("T5/T6/T7"),
    "evaluate": _todo("T9"),
    "explain": _todo("T8"),
    "drift": _todo("T12"),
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
        "--steps", nargs="+", default=["all"], choices=["all", *STEPS],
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
