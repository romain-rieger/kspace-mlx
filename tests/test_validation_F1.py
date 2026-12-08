"""F1t: float32 error of the k-space scheme vs the exact solution, target grid, reduced Nt (Phase 2).

Periodic 2048 x 1024 grid, narrow-band 1 MHz packet (benchmarks/precision_float32.py),
mlx backend, Nt = 2000. Reference: exact spectral solution in float64.
Tolerance 1e-3 (CLAUDE.md, multi-step analytical tests, float32). The full
Nt = 26 000 run is the benchmark script itself (docs/progress/phase-2.md, F1).
"""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")

_spec = importlib.util.spec_from_file_location(
    "precision_float32", Path(__file__).parents[1] / "benchmarks" / "precision_float32.py"
)
precision = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(precision)


@pytest.mark.validation
@pytest.mark.gpu
def test_float32_scheme_error_target_grid():
    rows, _ = precision.run(nt=2000, every=500, kind="narrowband", backend="mlx")
    e_inf = rows[:, 2].max()
    print(f"F1t: max e_inf over 2000 steps = {e_inf:.3e}")
    assert e_inf < 1e-3
