"""Validation cases C4b (strong density contrast) and C4c (free surface) against k-Wave (Phase 3, V4b, V4c).

References: tests/reference/C4b_rho{2,10,100}.h5 (matlab/ref_C4b.m), C4c_{normal,oblique}.h5
(matlab/ref_C4c.m). numpy vs DataCast='off', mlx vs 'single'. C4b also checks stability
over 5000 steps: the largest |p| over the last 1000 steps does not exceed that over
the first 4000 (no growth).
"""

import numpy as np
import pytest

from tests.cases import errors, load, run_from_inputs

TOL = {"numpy": 1e-6, "mlx": 1e-3}
KWAVE_RUN = {"numpy": "double", "mlx": "single"}
CASES = ["C4b_rho2", "C4b_rho10", "C4b_rho100", "C4c_normal", "C4c_oblique"]


@pytest.mark.validation
@pytest.mark.parametrize("case", CASES)
def test_matches_kwave(backend_name, case):
    ref_all = load(case)
    out = run_from_inputs(ref_all["inputs"], backend_name)
    ref = ref_all[KWAVE_RUN[backend_name]]
    assert set(out) == set(ref), sorted(set(out) ^ set(ref))
    bad = []
    for key in sorted(ref):
        e_inf, e_2 = errors(np.ravel(out[key]), np.ravel(ref[key]))
        print(f"{case} {backend_name} {key:18s} e_inf = {e_inf:.3e}  e_2 = {e_2:.3e}")
        if not e_inf < TOL[backend_name]:
            bad.append((key, e_inf))
    assert not bad, bad
    if case.startswith("C4b"):
        p = np.abs(out["p"].astype(float))
        late, early = p[:, -1000:].max(), p[:, :-1000].max()
        print(f"{case} {backend_name}: max|p| last 1000 steps / before = {late / early:.2e}")
        assert late <= early
