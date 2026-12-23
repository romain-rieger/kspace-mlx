"""Validation cases C6: nonlinearity against k-Wave (Phase 7, V-C6, V-C6as).

References: tests/reference/C6_*.h5 (matlab/ref_C6.m).
numpy vs DataCast='off', mlx vs DataCast='single'; every recorded output compared.
"""

import numpy as np
import pytest

from tests.cases import errors, load, run_from_inputs

TOL = {"numpy": 1e-6, "mlx": 1e-3}  # CLAUDE.md, validation protocol
KWAVE_RUN = {"numpy": "double", "mlx": "single"}
CASES = ["C6_lossless", "C6_powerlaw", "C6_stokes", "C6_bona0", "C6_hetero", "C6_as_piston", "C6_as_stokes"]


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


@pytest.mark.validation
def test_nonlinearity_is_visible_in_the_references():
    """The comparison is only meaningful if the linear solution differs well above the tolerance."""
    ref = load("C6_lossless")
    linear = dict(ref["inputs"])
    del linear["BonA"]
    e_inf, _ = errors(np.ravel(run_from_inputs(linear, "numpy")["p"]), np.ravel(ref["double"]["p"]))
    print(f"C6 linear vs nonlinear: e_inf = {e_inf:.3e}")
    assert e_inf > 1e-2
