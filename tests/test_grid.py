"""KGrid against k-Wave's kWaveGrid and makeTime (Phase 1, T2-T3).

Reference: tests/reference/grid.h5, written by matlab/ref_grid.m.
"""

from pathlib import Path

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.io_kwave import read_h5

REF = read_h5(Path(__file__).parent / "reference" / "grid.h5")
TOL = 1e-14


def _rel(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), np.finfo(float).tiny)


def _grid(g):
    return KGrid(int(g["Nx"]), g["dx"], int(g["Ny"]), g["dy"])


@pytest.mark.parametrize("name", ["grid1", "grid2", "grid3"])
def test_grid_vectors_match_kwave(name):
    g = REF[name]
    kgrid = _grid(g)
    for field in ("kx_vec", "ky_vec", "x_vec", "y_vec"):
        ref = np.ravel(g[field])
        assert getattr(kgrid, field).shape == ref.shape, field
        assert _rel(getattr(kgrid, field), ref) < TOL, field
    assert kgrid.k.shape == (kgrid.Nx, kgrid.Ny)
    assert _rel(kgrid.k, g["k"]) < TOL
    for field in ("k_max", "kx_max", "ky_max"):
        assert getattr(kgrid, field) == pytest.approx(g[field], rel=TOL), field


@pytest.mark.parametrize("name", ["time1", "time2", "time3", "time4", "time5"])
def test_make_time_matches_kwave(name):
    m = REF[name]
    kgrid = _grid(REF[f"grid{int(m['grid'])}"])
    cfl = None if m["cfl"] < 0 else m["cfl"]
    t_end = None if m["t_end"] < 0 else m["t_end"]
    kgrid.make_time(m["sound_speed"], cfl=cfl, t_end=t_end)
    assert kgrid.Nt == int(m["Nt"])
    assert kgrid.dt == pytest.approx(m["dt"], rel=1e-15)
    assert _rel(kgrid.t_array, m["t_array"]) < 1e-15


def test_set_time():
    kgrid = KGrid(64, 1e-4, 32, 1e-4)
    kgrid.set_time(10, 2e-8)
    assert kgrid.Nt == 10 and kgrid.dt == 2e-8
    np.testing.assert_allclose(kgrid.t_array, np.arange(10) * 2e-8)
