"""Validation cases C4b (strong density contrast) and C4c (free surface) against k-Wave (Phase 3, V4b, V4c).

References: tests/reference/C4b_rho{2,10,100}.h5 (matlab/ref_C4b.m), C4c_{normal,oblique}.h5
(matlab/ref_C4c.m). numpy vs DataCast='off', mlx vs 'single'. C4b also checks stability
over 5000 steps: the largest |p| over successive windows of 1000 steps does not grow.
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
        # stability (strengthened after the /ship review, Phase 3): the maximum of |p| over
        # successive windows of 1000 steps must not grow once the direct pulse has passed
        p = np.abs(out["p"].astype(float))
        windows = [p[:, i:i + 1000].max() for i in range(0, p.shape[1], 1000)]
        print(f"{case} {backend_name}: max|p| per 1000 steps = " + " ".join(f"{w:.2e}" for w in windows))
        assert all(b <= a for a, b in zip(windows, windows[1:]))
