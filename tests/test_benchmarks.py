"""Benchmark scripts write their results outside the tracked tree (CLAUDE.md: generated data is not committed)."""

import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("precision_float32", ROOT / "benchmarks" / "precision_float32.py")
precision = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(precision)


def test_default_output_is_git_ignored():
    out = precision.default_output("narrowband", 2048, 1024, 26000)
    assert out.parent == ROOT / "benchmarks" / "results"
    ignored = subprocess.run(["git", "check-ignore", "-q", str(out)], cwd=ROOT).returncode == 0
    assert ignored
