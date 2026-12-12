"""Validation of the production case against kspaceFirstOrderAS (Phase 6a, V-P1 to V-P3).

docs/progress/phase-6.md. References: tests/reference/P6_<case>.h5 (matlab/ref_P6.m), built from
the inputs exported by examples/sylgard_absorber (production preset, dx = 0.3 mm): full duration
with 8 time-series sensor points (p, u_non_staggered) and p_max_all; and P6_<case>_t130.h5,
stopped at t = 130 us (burst crossing the sample) with the full-grid p_final and u_final. At the
full duration the final fields are residues (down to 9e-5 of the field maximum), below the float32
floor: phase-6.md §3. numpy vs DataCast='off', mlx vs 'single'.
"""

import numpy as np
import pytest

from examples.sylgard_absorber.case import Params, build_case, truncate
from examples.sylgard_absorber.export import parse_case
from tests.cases import errors, load, run_from_inputs

TOL = {"numpy": 1e-6, "mlx": 1e-3}  # CLAUDE.md, validation protocol
KWAVE_RUN = {"numpy": "double", "mlx": "single"}
CASES = ["REF20", "P20_a2_plan", "P20_a2_sortie_cone"]  # V-P1, V-P2, V-P3


@pytest.mark.validation
@pytest.mark.parametrize("case", CASES)
def test_reference_inputs_are_those_of_the_builder(case):
    """The reference was computed on the inputs of examples/sylgard_absorber (no retyped parameter)."""
    inputs = load(f"P6_{case}")["inputs"]
    geometry, n_cycles, alpha, with_sample = parse_case(case)
    c = build_case(Params.production(), geometry, n_cycles, alpha, with_sample, dx=0.3e-3)
    assert (inputs["Nx"], inputs["Ny"], inputs["Nt"]) == (c["kgrid"].Nx, c["kgrid"].Ny, c["kgrid"].Nt)
    assert inputs["dt"] == c["kgrid"].dt
    for k, v in c["medium"].items():
        assert np.array_equal(np.asarray(inputs[k], dtype=float), np.asarray(v, dtype=float)), k
    for k, v in c["source"].items():
        if isinstance(v, str):
            assert inputs[k] == v, k
        else:
            assert np.array_equal(np.asarray(inputs[k], dtype=float).ravel(), np.asarray(v, dtype=float).ravel()), k


@pytest.mark.validation
@pytest.mark.parametrize("case", CASES)
def test_matches_kwave(backend_name, case):
    ref_all = load(f"P6_{case}")
    out = run_from_inputs(ref_all["inputs"], backend_name)
    ref = ref_all[KWAVE_RUN[backend_name]]
    assert set(out) == set(ref), sorted(set(out) ^ set(ref))
    bad = []
    for key in sorted(ref):
        e_inf, e_2 = errors(np.ravel(out[key]), np.ravel(ref[key]))
        print(f"P6 {case} {backend_name} {key:18s} e_inf = {e_inf:.3e}  e_2 = {e_2:.3e}")
        if not e_inf < TOL[backend_name]:
            bad.append((key, e_inf))
    assert not bad, bad


FINAL_CASES = [f"{c}_t130" for c in CASES]  # full-grid outputs at t = 130 us


@pytest.mark.validation
@pytest.mark.parametrize("case", FINAL_CASES)
def test_reference_inputs_at_130_us_are_those_of_the_builder(case):
    inputs = load(f"P6_{case}")["inputs"]
    geometry, n_cycles, alpha, with_sample = parse_case(case.removesuffix("_t130"))
    c = truncate(build_case(Params.production(), geometry, n_cycles, alpha, with_sample, dx=0.3e-3), 130e-6)
    assert (inputs["Nx"], inputs["Ny"], inputs["Nt"], inputs["dt"]) == (c["kgrid"].Nx, c["kgrid"].Ny, c["kgrid"].Nt, c["kgrid"].dt)
    for k, v in list(c["medium"].items()) + [(k, v) for k, v in c["source"].items() if not isinstance(v, str)]:
        assert np.array_equal(np.asarray(inputs[k], dtype=float).ravel(), np.asarray(v, dtype=float).ravel()), k


@pytest.mark.validation
@pytest.mark.parametrize("case", FINAL_CASES)
def test_final_fields_match_kwave(backend_name, case):
    test_matches_kwave(backend_name, case)


# V-P4 references (Romain, 2026-12-13, option a): u_r = 0 on the axis and the value k-Wave records
# there for u_non_staggered comes from its periodic half-cell shift along r; it is recorded at the
# off-axis reference points only (phase-6.md §3).
PRODUCTION_STEP = {"P6_P20_a2_plan_dx01": {"p", "p_max_all"},
                   "P6_P20_a2_plan_dx01_offaxis": {"ux_non_staggered", "uy_non_staggered"}}


@pytest.mark.validation
@pytest.mark.gpu
@pytest.mark.parametrize("name", sorted(PRODUCTION_STEP))
def test_production_step_matches_kwave_single(name):
    """V-P4: flat sample at dx = 0.1 mm (1985 x 250, Nt 17 115), mlx vs k-Wave single only
    (k-Wave double ~30 min, numpy ~75 min; phase-6.md). p and p_max_all at all reference points,
    u_non_staggered at the off-axis ones."""
    pytest.importorskip("mlx.core")
    ref_all = load(name)
    inputs = ref_all["inputs"]
    c = build_case(Params.production(), "plan", 20, 2.0, True, dx=0.1e-3)
    assert (inputs["Nx"], inputs["Ny"], inputs["Nt"], inputs["dt"]) == (c["kgrid"].Nx, c["kgrid"].Ny, c["kgrid"].Nt, c["kgrid"].dt)
    out = run_from_inputs(inputs, "mlx")
    ref = ref_all["single"]
    assert set(out) == set(ref) == PRODUCTION_STEP[name]
    bad = []
    for key in sorted(ref):
        e_inf, e_2 = errors(np.ravel(out[key]), np.ravel(ref[key]))
        print(f"{name} mlx {key:18s} e_inf = {e_inf:.3e}  e_2 = {e_2:.3e}")
        if not e_inf < TOL["mlx"]:
            bad.append((key, e_inf))
    assert not bad, bad
