"""A2: far-field directivity of a strip velocity source vs the 2D Rayleigh models (Phase 2).

Strip of width 2a (31 cells, ka = 6.5) along y, ux tone burst (20 cycles,
1 MHz), free field (no baffle), numpy backend. Directivity D(theta) = max|p|
on an arc of radius R = 200 cells (R / (a^2 / lambda) ~ 12), corrected by
sqrt(r / R) for the rounding of the arc to grid points, normalised on axis.
Far-field models (2D Rayleigh integrals):
* rigid baffle (monopole line sources): D = |sinc(k a sin theta)|;
* pressure-release baffle / free force dipole: D = |cos theta sinc(k a sin theta)|.
Result (phase-2.md, A2): u_mode='additive' radiates as the dipole model
(e_2 = 0.062 vs 0.096 for the rigid baffle). Criterion (to be confirmed by
Romain): the dipole model fits best and e_2(dipole) < 0.1.
"""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d

C0, RHO0, F0 = 1500.0, 1000.0, 1e6


def directivity(mode, backend="numpy"):
    Nx, Ny, dx = 288, 480, 1e-4
    kgrid = KGrid(Nx, dx, Ny, dx)
    kgrid.make_time(C0, cfl=0.3)
    lam = C0 / F0
    xs, yc, R, a_cells = 30, Ny // 2, 200, 15
    kgrid.set_time(int((R * dx * 1.1 + 20 * lam) / C0 / kgrid.dt) + 200, kgrid.dt)
    nb = int(round(20 / F0 / kgrid.dt))
    x = np.arange(nb) / (nb - 1)
    w = np.ones(nb)
    lo, hi = x < 0.1, x > 0.9
    w[lo] = 0.5 * (1 + np.cos(2 * np.pi / 0.2 * (x[lo] - 0.1)))
    w[hi] = 0.5 * (1 + np.cos(2 * np.pi / 0.2 * (x[hi] - 0.9)))
    burst = np.sin(2 * np.pi * F0 * np.arange(nb) * kgrid.dt) * w
    strip = np.zeros((Nx, Ny), dtype=bool)
    strip[xs, yc - a_cells : yc + a_cells + 1] = True
    theta = np.deg2rad(np.arange(0, 81, 2))
    ix = np.round(xs + R * np.cos(theta)).astype(int)
    iy = np.round(yc + R * np.sin(theta)).astype(int)
    mask = np.zeros((Nx, Ny), dtype=bool)
    mask[ix, iy] = True
    rows = np.searchsorted(np.flatnonzero(mask.ravel(order="F")), np.ravel_multi_index((ix, iy), (Nx, Ny), order="F"))
    out = kspace_first_order_2d(
        kgrid, {"sound_speed": C0, "density": RHO0},
        {"u_mask": strip, "ux": 1e-3 * burst[None, :], "u_mode": mode},
        {"mask": mask, "record": ("p",)}, backend=backend, pml_size=20,
    )
    r = np.hypot(ix - xs, iy - yc) * dx
    amp = np.abs(out["p"][rows]).max(axis=1) * np.sqrt(r / (R * dx))
    th = np.arctan2(iy - yc, ix - xs)
    s = np.sinc(2 * np.pi / lam * (2 * a_cells + 1) * dx / 2 * np.sin(th) / np.pi)
    return amp / amp[0], np.abs(s), np.abs(np.cos(th) * s)


def e2(a, ref):
    return np.linalg.norm(a - ref) / np.linalg.norm(ref)


@pytest.mark.validation
def test_additive_velocity_strip_radiates_as_a_dipole():
    D, rigid, dipole = directivity("additive")
    e_rigid, e_dipole = e2(D, rigid), e2(D, dipole)
    print(f"A2 additive: e_2 vs rigid baffle {e_rigid:.3f}, vs dipole {e_dipole:.3f}")
    assert e_dipole < e_rigid
    assert e_dipole < 0.1
