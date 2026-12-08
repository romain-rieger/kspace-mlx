"""Validation case C2: PML performance (Phase 1, V2).

Small domain with PML vs large domain without reflection in the time window,
same Gaussian p0 and same physical sensor positions. Reflection level per
sensor: R = 20 log10( max_t|p_small - p_large| / max_t|p_large| ).
Reference: tests/reference/C2.h5 (matlab/ref_C2.m).
"""

import numpy as np
import pytest

from tests.cases import errors, load, run_from_inputs

REF = load("C2")
TOL = {"numpy": 1e-6, "mlx": 1e-3}  # CLAUDE.md, validation protocol (provisional)
TOL_R_DB = 0.1  # numpy vs k-Wave double, confirmed by Romain (2026-12-08)
# mlx (float32): R is set by rounding (floor about -104 dB), not by the PML, so
# it is compared with a threshold instead of k-Wave single. -90 dB lies 14 dB
# above the float32 floor and 9.5 dB below a PML of half the default thickness
# (-80.5 dB). Choice and measurements: docs/formulation.md §3 (Romain, 2026-12-08).
R_MAX_FLOAT32_DB = -90.0
KWAVE_RUN = {"numpy": "double", "mlx": "single"}


def reflection_db(p_small, p_large):
    return 20 * np.log10(np.max(np.abs(p_small - p_large), axis=1) / np.max(np.abs(p_large), axis=1))


@pytest.mark.validation
def test_C2_pml_reflection_matches_kwave(backend_name):
    run = KWAVE_RUN[backend_name]
    out = {dom: run_from_inputs(REF[dom]["inputs"], backend_name)["p"] for dom in ("small", "large")}
    for dom in ("small", "large"):
        e_inf, e_2 = errors(out[dom], REF[dom][run]["p"])
        print(f"C2 {dom} {backend_name}: e_inf = {e_inf:.3e}, e_2 = {e_2:.3e}")
        assert e_inf < TOL[backend_name], f"{dom}: e_inf = {e_inf:.3e}"
    R = reflection_db(out["small"], out["large"])
    R_ref = reflection_db(REF["small"][run]["p"], REF["large"][run]["p"])
    print(f"C2 {backend_name}: R = {np.round(R, 2)} dB, k-Wave {run}: {np.round(R_ref, 2)} dB")
    if backend_name == "numpy":
        assert np.max(np.abs(R - R_ref)) < TOL_R_DB
    else:
        assert np.max(R) < R_MAX_FLOAT32_DB, f"R = {np.max(R):.1f} dB"
