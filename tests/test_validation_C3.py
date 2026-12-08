"""Validation case C3 against k-Wave: time-varying sources and all sensor outputs (Phase 2, V3).

Reference: tests/reference/C3<x>.h5 (matlab/ref_C3.m). numpy (float64) is
compared with DataCast='off', mlx (float32) with DataCast='single'. Every
output recorded by k-Wave is compared (p, p_max, p_min, p_rms, p_max_all,
p_min_all, p_final, ux, uy, ux/uy_non_staggered, ux/uy_final, Ix, Iy, Ix/Iy_avg).
"""

import numpy as np
import pytest

from tests.cases import errors, load, run_from_inputs

TOL = {"numpy": 1e-6, "mlx": 1e-3}  # CLAUDE.md, validation protocol
KWAVE_RUN = {"numpy": "double", "mlx": "single"}
VARIANTS = ["C3a", "C3b", "C3c", "C3d", "C3e", "C3f", "C3g"]


@pytest.mark.validation
@pytest.mark.parametrize("variant", VARIANTS)
def test_C3_matches_kwave(backend_name, variant):
    case = load(variant)
    out = run_from_inputs(case["inputs"], backend_name)
    ref = case[KWAVE_RUN[backend_name]]
    assert set(out) == set(ref), sorted(set(out) ^ set(ref))
    worst = []
    for key in sorted(ref):
        a, b = np.ravel(out[key]), np.ravel(ref[key])
        assert a.shape == b.shape, key
        e_inf, e_2 = errors(a, b)
        worst.append((e_inf, key, e_2))
        print(f"{variant} {backend_name} {key:18s} e_inf = {e_inf:.3e}  e_2 = {e_2:.3e}")
    bad = [(k, e) for e, k, _ in worst if not e < TOL[backend_name]]
    assert not bad, bad
