"""A1: plane-wave amplitude radiated by a full-width line source (Phase 2). docs/formulation.md §4.

Line source along y at x = x_s, periodic along y (no PML along y), PML along x.
Jump conditions across the one-cell-thick line, with the k-Wave scaling of
source.py:
* p additive: each step adds 2 c0 dt s / dx to p, i.e. a mass source of
  surface density rate Q = 2 s / c0; [u] = Q / rho0 splits into two waves of
  velocity +-s / (rho0 c0): p = s on both sides (monopole, same sign);
* p dirichlet: p = s on the line: p = s on both sides;
* ux additive: each step adds 2 c0 dt s_u / dx to ux, i.e. a surface force
  with [p] = 2 rho0 c0 s_u: p = +rho0 c0 s_u forward, -rho0 c0 s_u backward
  (dipole);
* ux dirichlet: ux = s_u on the line: p = rho0 c0 s_u forward.
Metric: |max|p| / expected - 1| over a 20-cycle tone burst (Tukey 0.2),
and the sign of the back wave relative to the front wave.
Tolerance 1e-2 (phase-2.md, to be confirmed by Romain).
"""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d

C0, RHO0, F0 = 1500.0, 1000.0, 1e6
TOL = 1e-2


def _burst(dt, n_cycles=20, ratio=0.2):
    nb = int(round(n_cycles / F0 / dt))
    x = np.arange(nb) / (nb - 1)
    w = np.ones(nb)
    lo, hi = x < ratio / 2, x > 1 - ratio / 2
    w[lo] = 0.5 * (1 + np.cos(2 * np.pi / ratio * (x[lo] - ratio / 2)))
    w[hi] = 0.5 * (1 + np.cos(2 * np.pi / ratio * (x[hi] - 1 + ratio / 2)))
    return np.sin(2 * np.pi * F0 * np.arange(nb) * dt) * w


CASES = [  # (field, mode, expected forward amplitude per unit signal, sign of back / front)
    ("p", "additive", 1.0, +1),
    ("p", "dirichlet", 1.0, +1),
    ("p", "additive-no-correction", 1.0, +1),
    ("ux", "additive", RHO0 * C0, -1),
    ("ux", "dirichlet", RHO0 * C0, -1),
    ("ux", "additive-no-correction", RHO0 * C0, -1),
]


@pytest.mark.parametrize("field, mode, expected, sign", CASES)
def test_plane_wave_amplitude(backend_name, field, mode, expected, sign):
    Nx, Ny, dx = 512, 16, 1e-4
    kgrid = KGrid(Nx, dx, Ny, dx)
    kgrid.make_time(C0, cfl=0.3)
    kgrid.set_time(1400, kgrid.dt)
    amp = 1e5 if field == "p" else 1e-2
    sig = amp * _burst(kgrid.dt)[None, :]
    line = np.zeros((Nx, Ny), dtype=bool)
    line[200, :] = True
    sensor = np.zeros((Nx, Ny), dtype=bool)
    sensor[[100, 300], 8] = True  # rows: back (x = 100), front (x = 300)
    key_mask, key_mode = ("p_mask", "p_mode") if field == "p" else ("u_mask", "u_mode")
    source = {key_mask: line, field: sig, key_mode: mode}
    out = kspace_first_order_2d(
        kgrid, {"sound_speed": C0, "density": RHO0}, source, {"mask": sensor, "record": ("p",)},
        backend=backend_name, pml_size=(20, 0), pml_alpha=(2.0, 0.0),
    )
    back, front = out["p"].astype(float)
    err = abs(np.max(np.abs(front)) / (expected * amp) - 1)
    corr = np.corrcoef(front, back)[0, 1]
    print(f"{field} {mode} {backend_name}: amplitude error {err:.2e}, corr(front, back) {corr:+.3f}")
    assert err < TOL
    assert np.sign(corr) == sign and abs(corr) > 0.9
