"""Validation case C2b: PML sweep, broadband source near a corner (Phase 2, V2b).

Reference: tests/reference/C2b.h5 (matlab/ref_C2b.m). PML outside a 96 x 96
user grid, size 10 / 20 / 40, alpha 1 / 2 / 4, vs a 400 x 400 domain without
reflection in the time window. R = 20 log10(max_t|p_small - p_large| / max_t|p_large|)
per sensor (grazing incidence along the edges).
Criteria (phase-2.md):
* numpy vs k-Wave double: e_inf < 1e-6 per run; |R - R_kWave| < 0.1 dB;
* mlx vs k-Wave single: e_inf < 1e-3 per run; R < max(R_kWave_double + 0.5 dB, -90 dB)
  (the PML sets R down to the float32 floor; 0.5 dB margin to be confirmed by Romain).
"""

import numpy as np
import pytest

from tests.cases import errors, load, run_from_inputs

REF = load("C2b")
CONFIGS = [f"s{s}_a{a}" for s in (10, 20, 40) for a in (1, 2, 4)]
TOL = {"numpy": 1e-6, "mlx": 1e-3}
KWAVE_RUN = {"numpy": "double", "mlx": "single"}
TOL_R_DB = 0.1
MARGIN_FLOAT32_DB = 0.5
R_FLOOR_FLOAT32_DB = -90.0

_large = {}


def large(backend):
    if backend not in _large:
        _large[backend] = run_from_inputs(REF["large"]["inputs"], backend)["p"]
    return _large[backend]


def reflection_db(p_small, p_large):
    return 20 * np.log10(np.max(np.abs(p_small - p_large), axis=1) / np.max(np.abs(p_large), axis=1))


@pytest.mark.validation
@pytest.mark.parametrize("config", CONFIGS)
def test_C2b_pml_sweep_matches_kwave(backend_name, config):
    run = KWAVE_RUN[backend_name]
    p_large = large(backend_name)
    e_inf, _ = errors(p_large, REF["large"][run]["p"])
    assert e_inf < TOL[backend_name], f"large: e_inf = {e_inf:.3e}"
    p_small = run_from_inputs(REF[config]["inputs"], backend_name)["p"]
    e_inf, e_2 = errors(p_small, REF[config][run]["p"])
    R = reflection_db(p_small, p_large)
    R_double = reflection_db(REF[config]["double"]["p"], REF["large"]["double"]["p"])
    print(f"C2b {config} {backend_name}: e_inf {e_inf:.2e}; R = {np.round(R, 1)} dB; "
          f"k-Wave double {np.round(R_double, 1)} dB")
    assert e_inf < TOL[backend_name], f"e_inf = {e_inf:.3e}"
    if backend_name == "numpy":
        assert np.max(np.abs(R - R_double)) < TOL_R_DB
    else:
        bound = np.maximum(R_double + MARGIN_FLOAT32_DB, R_FLOOR_FLOAT32_DB)
        assert np.all(R < bound), f"R - bound = {np.round(R - bound, 2)} dB"
