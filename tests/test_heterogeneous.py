"""Heterogeneous media in the 2D solver (Phase 3, H1, H2). docs/formulation.md §1, §4."""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d
from kspace_mlx.source import prepare_source

TOL = {"numpy": 1e-13, "mlx": 1e-6}


def _setup(Nx=48, Ny=40, Nt=60):
    kgrid = KGrid(Nx, 1e-4, Ny, 8e-5)
    kgrid.make_time(1500.0)
    kgrid.set_time(Nt, kgrid.dt)
    ix, iy = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing="ij")
    p0 = np.exp(-((ix - 20) ** 2 + (iy - 18) ** 2) / 8.0)
    line = np.zeros((Nx, Ny), dtype=bool)
    line[10, 5:30] = True
    sensor = np.zeros((Nx, Ny), dtype=bool)
    sensor[[30, 25, 40], [20, 8, 33]] = True
    return kgrid, p0, line, sensor


@pytest.mark.parametrize("pml_inside", [True, False])
def test_uniform_maps_equal_homogeneous(backend_name, pml_inside):
    """H1: c0, rho0 given as uniform (Nx, Ny) arrays give the homogeneous result."""
    kgrid, p0, line, sensor = _setup()
    shape = (kgrid.Nx, kgrid.Ny)
    source = {"p0": p0, "u_mask": line, "ux": 1e-3 * np.sin(np.arange(30) * 0.4)[None, :]}
    rec = {"mask": sensor, "record": ("p", "u", "p_final")}
    kw = dict(backend=backend_name, pml_size=8, pml_inside=pml_inside)
    hom = kspace_first_order_2d(kgrid, {"sound_speed": 1500.0, "density": 1000.0}, source, rec, **kw)
    het = kspace_first_order_2d(
        kgrid, {"sound_speed": np.full(shape, 1500.0), "density": np.full(shape, 1000.0)}, source, rec, **kw
    )
    for key in hom:
        rel = np.max(np.abs(het[key] - hom[key])) / np.max(np.abs(hom[key]))
        assert rel < TOL[backend_name], f"{key}: {rel:.2e}"


def test_source_scaling_uses_c0_at_the_source_points():
    """H2: one row per point -> c0 at each point; a single row -> c0 at the first mask point (k-Wave 1.4.1)."""
    kgrid, _, line, _ = _setup()
    c0 = np.full((kgrid.Nx, kgrid.Ny), 1500.0)
    pts = np.argwhere(line.T)[:, ::-1]  # column-major order of the mask: (ix, iy) sorted by iy
    c_pts = 1400.0 + 10.0 * np.arange(len(pts))
    c0[pts[:, 0], pts[:, 1]] = c_pts
    dt, dx, dy = kgrid.dt, kgrid.dx, kgrid.dy
    sig1 = np.ones((1, 4))
    sigN = np.ones((len(pts), 4))
    s = prepare_source({"p_mask": line, "p": sigN}, kgrid, c0, dt)
    np.testing.assert_allclose(s.p.signal[:, 0], 2 * dt / (2 * c_pts * dx), rtol=1e-15)
    s = prepare_source({"p_mask": line, "p": sig1}, kgrid, c0, dt)
    np.testing.assert_allclose(s.p.signal[:, 0], 2 * dt / (2 * c_pts[0] * dx), rtol=1e-15)
    s = prepare_source({"p_mask": line, "p": sigN, "p_mode": "dirichlet"}, kgrid, c0, dt)
    np.testing.assert_allclose(s.p.signal[:, 0], 1 / (2 * c_pts**2), rtol=1e-15)
    s = prepare_source({"u_mask": line, "ux": sigN, "uy": sig1}, kgrid, c0, dt)
    np.testing.assert_allclose(s.ux.signal[:, 0], 2 * c_pts * dt / dx, rtol=1e-15)
    np.testing.assert_allclose(s.uy.signal[:, 0], 2 * c_pts[0] * dt / dy, rtol=1e-15)
