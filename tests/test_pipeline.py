"""Smoke tests for the pipeline CLI wiring and the evaluation gate."""

import json

import pytest

from src.pipeline import STEPS, _gate


def test_steps_are_in_pipeline_order():
    assert list(STEPS) == ["data", "features", "train", "evaluate", "explain", "drift", "gate"]


class _Cfg:
    def __init__(self, path):
        self._p = path

    def path(self, _):
        return self._p


def _metrics(tmp_path, passed: bool):
    p = tmp_path / "metrics.json"
    check = {"pass": passed, "value": 1.0}
    p.write_text(json.dumps({"gate": {"ebm_prauc_beats_naive": check, "passed": passed}}))
    return _Cfg(p)


def test_gate_passes_silently(tmp_path):
    _gate(_metrics(tmp_path, True))


def test_gate_failure_exits_nonzero(tmp_path):
    # CI relies on this: a failing gate must stop the training workflow.
    with pytest.raises(SystemExit, match="FAILED"):
        _gate(_metrics(tmp_path, False))


def test_streamlit_cloud_requirements_match_serving_requirements():
    from src.config import ROOT

    def pkgs(path):
        lines = (ROOT / path).read_text().splitlines()
        return {ln.split("#")[0].strip() for ln in lines if ln.strip() and not ln.startswith("#")}

    assert pkgs("src/app/requirements.txt") == pkgs("requirements-serve.txt")
