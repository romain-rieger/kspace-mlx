"""Axisymmetric solver: input checks, radial PML, grid expansion, p0 smoothing (Phase 4, S1-S3).

k-Wave 1.4.1 conventions (kspaceFirstOrderAS.m, getPML.m, kspaceFirstOrder_expandGridMatrices.m,
kspaceFirstOrder_inputChecking.m), docs/progress/phase-4.md.
"""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.io_kwave import read_h5
from kspace_mlx.medium import extend
from kspace_mlx.pml import pml_profile
from kspace_mlx.solver_as import kspace_first_order_as, smooth_p0_axisymmetric
from tests.cases import REFERENCE_DIR

WATER = {"sound_speed": 1500.0, "density": 1000.0}


def _grid(Nx=48, Ny=24, Nt=20):
    kgrid = KGrid(Nx, 1e-4, Ny, 1e-4)
    kgrid.make_time(1500.0)
    kgrid.set_time(Nt, kgrid.dt)
    return kgrid


def _p0(shape=(48, 24)):
    p0 = np.zeros(shape)
    p0[24, :3] = 1.0
    return p0


def _sensor(shape=(48, 24), record=("p",)):
    mask = np.zeros(shape, dtype=bool)
    mask[30, 0] = mask[20, 5] = True
    return {"mask": mask, "record": record}


def test_only_wswa_fft_is_supported():
    """S1: RadialSymmetry other than 'WSWA-FFT' is not implemented."""
    with pytest.raises(NotImplementedError, match="WSWA-FFT"):
        kspace_first_order_as(_grid(), WATER, {"p0": _p0()}, _sensor(), radial_symmetry="WSWS-FFT", pml_size=4)


def test_alpha_coeff_alone_selects_stokes():
    """S1: in the axisymmetric code any alpha_coeff selects Stokes absorption (as k-Wave)."""
    kw = dict(pml_size=4)
    a = kspace_first_order_as(_grid(), {**WATER, "alpha_coeff": 5.0}, {"p0": _p0()}, _sensor(), **kw)["p"]
    b = kspace_first_order_as(_grid(), {**WATER, "alpha_coeff": 5.0, "alpha_mode": "stokes"}, {"p0": _p0()}, _sensor(), **kw)["p"]
    c = kspace_first_order_as(_grid(), WATER, {"p0": _p0()}, _sensor(), **kw)["p"]
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)
    with pytest.raises(ValueError, match="alpha_mode"):
        kspace_first_order_as(_grid(), {**WATER, "alpha_coeff": 5.0, "alpha_mode": "no_dispersion"},
                              {"p0": _p0()}, _sensor(), **kw)


@pytest.mark.parametrize("pml_size", [(25, 4), (4, 25)])
def test_pml_inside_must_fit(pml_size):
    """S1: PML inside needs 2 pml_x <= Nx and pml_y <= Ny, as kspaceFirstOrder_inputChecking.m
    (radial PML on the outer side only). Limit corrected after the Phase 4 /ship review (finding 3:
    k-Wave rejects only 2 pml_x > Nx or pml_y > Ny)."""
    with pytest.raises(ValueError, match="pml_size"):
        kspace_first_order_as(_grid(), WATER, {"p0": _p0()}, _sensor(), pml_size=pml_size)
    for fits in ((24, 4), (4, 24)):
        kspace_first_order_as(_grid(), WATER, {"p0": _p0()}, _sensor(), pml_size=fits)


def test_medium_as_an_object_with_attributes():
    """/ship finding 1: the medium may be any object with k-Wave attributes, as in the 2D solver."""
    from collections import namedtuple

    class Water:
        sound_speed = 1500.0
        density = 1000.0

    ref = kspace_first_order_as(_grid(), WATER, {"p0": _p0()}, _sensor(), pml_size=4)["p"]
    nt = namedtuple("Medium", "sound_speed density")(1500.0, 1000.0)
    for medium in (nt, Water()):
        p = kspace_first_order_as(_grid(), medium, {"p0": _p0()}, _sensor(), pml_size=4)["p"]
        assert np.array_equal(p, ref)


def test_absorption_fields_follow_kwave():
    """/ship finding 2: as kspaceFirstOrder_inputChecking.m, alpha_power alone selects the absorbing
    (Stokes) branch, which then needs alpha_coeff; alpha_mode without any absorption field is ignored."""
    with pytest.raises(ValueError, match="alpha_coeff"):
        kspace_first_order_as(_grid(), {**WATER, "alpha_power": 1.5}, {"p0": _p0()}, _sensor(), pml_size=4)
    ref = kspace_first_order_as(_grid(), WATER, {"p0": _p0()}, _sensor(), pml_size=4)["p"]
    p = kspace_first_order_as(_grid(), {**WATER, "alpha_mode": "no_dispersion"}, {"p0": _p0()}, _sensor(),
                              pml_size=4)["p"]
    assert np.array_equal(p, ref)


def test_radial_pml_and_expansion_on_the_outer_side_only():
    """S2: radial PML profile and medium extension on the outer side only; outputs on the user grid."""
    for staggered in (False, True):
        full = pml_profile(40, 1e-4, 2e-8, 1500.0, 8, 2.0, staggered)
        outer = pml_profile(40, 1e-4, 2e-8, 1500.0, 8, 2.0, staggered, outer_only=True)
        assert np.array_equal(outer[:8], np.ones(8))
        assert np.array_equal(outer[8:], full[8:])
    m = np.arange(12.0).reshape(3, 4)
    e = extend(m, 2, 3, outer_y_only=True)
    assert e.shape == (7, 7)
    assert np.array_equal(e[2:5, :4], m)
    assert np.array_equal(e[2:5, 4:], np.repeat(m[:, -1:], 3, axis=1))
    out = kspace_first_order_as(_grid(), WATER, {"p0": _p0()}, _sensor(record=("p", "p_final", "p_max_all")),
                                pml_inside=False, pml_size=(6, 5))
    assert out["p_final"].shape == (48, 24)
    assert out["p_max_all"].shape == (48, 24)


def test_p0_smoothing_on_the_mirrored_grid_matches_kwave():
    """S3: p0 is smoothed on the grid mirrored to 4 Ny with the p symmetry, then trimmed."""
    ref = read_h5(REFERENCE_DIR / "as_smooth.h5")
    got = smooth_p0_axisymmetric(np.asarray(ref["p0"], dtype=float))
    want = np.asarray(ref["p0_smooth"], dtype=float)
    assert np.max(np.abs(got - want)) / np.max(np.abs(want)) < 1e-14
