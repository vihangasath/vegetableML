"""Smoke tests for the pipeline CLI wiring."""

from src.pipeline import STEPS, main


def test_steps_are_in_pipeline_order():
    assert list(STEPS) == ["data", "features", "train", "evaluate", "explain", "drift"]


def test_unimplemented_step_exits_nonzero_with_message(capsys):
    # Until a task implements a step, calling it must fail clearly (not silently succeed).
    assert main(["--steps", "drift"]) == 1
    assert "T12" in capsys.readouterr().err
