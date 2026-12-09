"""Benchmark harness (Phase 5, B1): every case runs and reports its timings.

docs/progress/phase-5.md. The cases are run here with a few steps only; the
timings themselves are not asserted (B6 has no pass criterion).
"""

import importlib.util
import json
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

from benchmarks.run import CASES, RESULTS, build_case, export_case, run_case

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("precision_float32", ROOT / "benchmarks" / "precision_float32.py")
precision = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(precision)

FIELDS = ("case", "backend", "grid", "nt_full", "steps", "ms_per_step", "total_s", "extrapolated_s", "peak_memory_bytes")


@pytest.mark.parametrize("name", sorted(CASES))
def test_case_runs_and_reports(name, backend_name, tmp_path):
    out = tmp_path / f"{name}_{backend_name}.json"
    res = run_case(name, backend_name, steps=3, small=True, out=out)
    saved = json.loads(out.read_text())
    for key in FIELDS:
        assert key in res and key in saved, key
    assert res["case"] == name and res["backend"] == backend_name and res["steps"] == 3
    for key in ("ms_per_step", "total_s", "extrapolated_s", "peak_memory_bytes"):
        assert res[key] > 0, key
    assert res["extrapolated_s"] == pytest.approx(res["ms_per_step"] * 1e-3 * res["nt_full"])


def test_target_case_has_the_target_size():
    """as_target: 2000 x 250 points, dx = 0.1 mm, PML 20 outside, 26 000 steps (CLAUDE.md, Target case)."""
    case = build_case("as_target", steps=5)
    kgrid = case["kgrid"]
    assert (kgrid.Nx, kgrid.Ny, kgrid.dx, kgrid.Nt) == (2000, 250, 1e-4, 5)
    assert case["nt_full"] == 26000
    assert case["solver"] == "as" and case["options"]["pml_inside"] is False and case["options"]["pml_size"] == 20


def test_export_holds_the_inputs(tmp_path):
    """The k-Wave timing script reads the case from this file (no retyped parameters)."""
    path = tmp_path / "as_water.h5"
    export_case("as_water", steps=7, path=path)
    case = build_case("as_water", steps=7)
    with h5py.File(path) as h:
        assert int(h["Nt"][()]) == 7 and int(h["Nx"][()]) == case["kgrid"].Nx
        assert np.array_equal(h["u_mask"][()].astype(bool), case["source"]["u_mask"])
        assert np.allclose(h["ux"][()].ravel(), np.ravel(case["source"]["ux"]))


def test_default_output_is_git_ignored():
    """Restored (Phase 2 test, removed by mistake in 35aefda; /ship review of Phase 5)."""
    out = precision.default_output("narrowband", 2048, 1024, 26000)
    assert out.parent == ROOT / "benchmarks" / "results"
    ignored = subprocess.run(["git", "check-ignore", "-q", str(out)], cwd=ROOT).returncode == 0
    assert ignored


def test_harness_default_output_is_git_ignored():
    """run.py writes its JSON results to a git-ignored folder (CLAUDE.md: generated data is not committed)."""
    out = RESULTS / "as_target_mlx.json"
    assert RESULTS == ROOT / "benchmarks" / "results"
    assert subprocess.run(["git", "check-ignore", "-q", str(out)], cwd=ROOT).returncode == 0


def test_time_per_step_excludes_the_set_up(monkeypatch, tmp_path):
    """ms_per_step is the slope between two step counts, as in matlab/bench_as.m (/ship review of Phase 5).

    A fake solver call costs 50 ms of set-up plus 2 ms per step: the slope is 2 ms,
    whereas the total time divided by the number of steps would give 3.7 ms for 30 steps.
    """
    import time

    import benchmarks.run as run

    def fake(case, backend):
        time.sleep(0.05 + 0.002 * case["kgrid"].Nt)

    monkeypatch.setattr(run, "_run", fake)
    res = run.run_case("as_water", "numpy", steps=30, small=True, out=tmp_path / "r.json")
    assert res["ms_per_step"] == pytest.approx(2.0, abs=0.4)
