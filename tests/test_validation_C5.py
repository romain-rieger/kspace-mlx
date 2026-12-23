"""Validation cases C5: power-law absorption against k-Wave (Phase 7, V-C5).

References: tests/reference/C5_*.h5 (matlab/ref_C5.m).
numpy vs DataCast='off', mlx vs DataCast='single'; every recorded output compared.
"""

import numpy as np
import pytest

from tests.cases import errors, load, run_from_inputs

TOL = {"numpy": 1e-6, "mlx": 1e-3}  # CLAUDE.md, validation protocol
KWAVE_RUN = {"numpy": "double", "mlx": "single"}
CASES = ["C5_y15", "C5_y105", "C5_y1", "C5_noabs", "C5_hetero", "C5_signfilter"]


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
