"""Validation case C1 against k-Wave (Phase 1, V1).

Homogeneous lossless medium, smoothed initial pressure p0, six point sensors
and the final field. Reference: tests/reference/C1.h5 (matlab/ref_C1.m).
numpy (float64) is compared with DataCast='off', mlx (float32) with
DataCast='single'.
"""

import pytest

from tests.cases import errors, load, run_from_inputs

REF = load("C1")
TOL = {"numpy": 1e-6, "mlx": 1e-3}  # CLAUDE.md, validation protocol (provisional)
KWAVE_RUN = {"numpy": "double", "mlx": "single"}


@pytest.mark.validation
@pytest.mark.parametrize("variant", ["C1a", "C1b", "C1c"])
def test_C1_matches_kwave(backend_name, variant):
    case = REF[variant]
    out = run_from_inputs(case["inputs"], backend_name)
    ref = case[KWAVE_RUN[backend_name]]
    for field in ("p", "p_final"):
        assert out[field].shape == ref[field].shape, field
        e_inf, e_2 = errors(out[field], ref[field])
        print(f"{variant} {backend_name} {field}: e_inf = {e_inf:.3e}, e_2 = {e_2:.3e}")
        assert e_inf < TOL[backend_name], f"{field}: e_inf = {e_inf:.3e}"
