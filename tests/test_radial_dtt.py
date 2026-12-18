"""Radial transforms by DCT/DST of length Ny (Phase 6a, D2 and D3).

docs/progress/phase-6.md, docs/formulation.md §5. The WSWA extension of length 4 Ny only
has the Ny odd radial harmonics k_q = (2q + 1) pi / (2 Ny dr); written on that basis, the
operators use real-to-real transforms of length Ny (Martucci, IEEE Trans. Signal Process.
42(5), 1994): DCT-III (nodes -> coefficients), DCT-II (coefficients -> nodes), DST-IV and
DCT-IV (staggered points). Same linear maps as the mirrored-FFT path in exact arithmetic.

D2: the transforms (computed with FFTs of length 2 Ny) vs scipy.fft; tolerances relative to
the dtype (CLAUDE.md: 1e-12 float64, 1e-5 float32).
D3: the radial operators and the whole solver with the switch radial.RADIAL_DTT on and off;
operators 1e-12 / 1e-5, solver 120 steps 1e-12 / 1e-4 (Phase 5 values, set by Romain).
"""

import numpy as np
import pytest
import scipy.fft as sfft

import kspace_mlx.radial as radial
from kspace_mlx.backend import get_backend
from kspace_mlx.grid import KGrid
from kspace_mlx.solver_as import kspace_first_order_as
from tests.test_optimisations import _as_case

TOL_UNIT = {"numpy": 1e-12, "mlx": 1e-5}
TOL_SOLVER = {"numpy": 1e-12, "mlx": 1e-4}
REFERENCE = {
    "dct2": lambda x: sfft.dct(x, 2, axis=1),
    "dct3": lambda x: sfft.dct(x, 3, axis=1),
    "dct4": lambda x: sfft.dct(x, 4, axis=1),
    "dst4": lambda x: sfft.dst(x, 4, axis=1),
}


@pytest.mark.parametrize("N", [37, 40, 85, 270])
@pytest.mark.parametrize("kind", sorted(REFERENCE))
def test_real_to_real_transform_matches_scipy(kind, N, backend_name):
    be = get_backend(backend_name)
    x = np.random.default_rng(N).standard_normal((6, N))
    t = radial.RealToRealTransforms(be, N)
    got = be.to_numpy(getattr(t, kind)(be.asarray(x)))
    ref = REFERENCE[kind](x)
    e = np.abs(got - ref).max() / np.abs(ref).max()
    print(f"{kind} N={N} {backend_name}: {e:.1e}")
    assert e < TOL_UNIT[backend_name]


@pytest.mark.parametrize("shape", [(64, 37), (48, 40)])
def test_operators_match_the_mirrored_fft_path(shape, backend_name, monkeypatch):
    be = get_backend(backend_name)
    grid = KGrid(shape[0], 1e-4, shape[1], 1e-4)
    rng = np.random.default_rng(1)
    fields = [rng.standard_normal(shape) for _ in range(4)]
    out = {}
    for flag in (False, True):
        monkeypatch.setattr(radial, "RADIAL_DTT", flag)
        ops = radial.RadialOperators(be, grid, 1500.0, 2e-8)
        ops.prepare_correction()
        p, ux, ur, s = (be.asarray(f) for f in fields)
        res = list(ops.grad_p(p)) + list(ops.div_u(ux, ur)) + [ops.correct(s, "ux"), ops.correct(s, "uy")]
        out[flag] = [be.to_numpy(r) for r in res]
    for name, a, b in zip(("dpdx", "dpdr", "duxdx", "durdr", "corr_p", "corr_ur"), out[False], out[True]):
        e = np.abs(a - b).max() / np.abs(a).max()
        print(f"{name} {shape} {backend_name}: {e:.1e}")
        assert e < TOL_UNIT[backend_name], (name, e)


def test_solver_matches_the_mirrored_fft_path(backend_name, monkeypatch):
    res = {}
    for flag in (False, True):
        monkeypatch.setattr(radial, "RADIAL_DTT", flag)
        kgrid, medium, source, sensor = _as_case()
        res[flag] = kspace_first_order_as(kgrid, medium, source, sensor, backend=backend_name, pml_size=10)
    assert sorted(res[False]) == sorted(res[True])
    worst = 0.0
    for key in res[False]:
        a, b = np.asarray(res[False][key], dtype=float), np.asarray(res[True][key], dtype=float)
        e = np.abs(a - b).max() / np.abs(a).max()
        worst = max(worst, e)
        assert e < TOL_SOLVER[backend_name], (key, e)
    print(f"RADIAL_DTT {backend_name}: worst e_inf vs mirrored FFT = {worst:.1e}")
