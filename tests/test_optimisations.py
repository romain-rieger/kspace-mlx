"""Optimisations of the time step leave the results unchanged (Phase 5, B2 and B3).

Each optimisation has a module switch; the test runs a case using every feature
with the switch off (reference path) and on. docs/progress/phase-5.md: numpy
1e-12 (B2), mlx 1e-4 (B3) over 120 steps, per output, max |difference| / max
|reference| (rounding accumulates with the number of steps; set by Romain).

- radial.AXIAL_FFT_FIRST: in the axisymmetric operators, the FFT along x is
  taken on the Nx x Ny field before the mirroring along r (forward), and after
  the truncation to Ny columns (inverse). Both maps are linear and act on
  different axes, so they commute: same result, a quarter of the x-FFT work.
- ``solver2d.COMPILE_STEP``: the source-free parts of the time step (u update,
  rho update, pressure) are compiled with ``mx.compile`` (fused element-wise
  kernels); a no-op on numpy.
- ``solver2d.PRECOMPUTED_SOURCE_CORRECTION``: an additive source with one signal
  for all its points injects s(n) M, with M the k-space source correction of the
  mask (computed once); correct(s(n) mask) = s(n) correct(mask) by linearity.
"""

import numpy as np
import pytest

import kspace_mlx.radial as radial
import kspace_mlx.solver2d as solver2d
from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d
from kspace_mlx.solver_as import kspace_first_order_as

TOL = {"numpy": 1e-12, "mlx": 1e-4}  # Romain, 2026-12-09 (phase-5.md §3)
RECORD = ("p", "u", "u_non_staggered", "p_max", "p_rms", "p_max_all", "p_final", "u_final", "I_avg")


def _as_case():
    Nx, Ny, dx = 96, 40, 1e-4
    kgrid = KGrid(Nx, dx, Ny, dx)
    kgrid.make_time(1500.0, cfl=0.3)
    kgrid.set_time(120, kgrid.dt)
    t = np.arange(kgrid.Nt) * kgrid.dt
    c = np.full((Nx, Ny), 1500.0)
    rho = np.full((Nx, Ny), 1000.0)
    alpha = np.zeros((Nx, Ny))
    c[50:70, :20], rho[50:70, :20], alpha[50:70, :20] = 1050.0, 1030.0, 2.0
    disc = np.zeros((Nx, Ny), dtype=bool)
    disc[10, :12] = True
    air = np.zeros((Nx, Ny), dtype=bool)
    air[70:, :] = True
    ring = np.zeros((Nx, Ny), dtype=bool)
    ring[30, 15:18] = True
    burst = np.sin(2 * np.pi * 1e6 * t) * (t < 4e-6)
    source = {"u_mask": disc | ring, "ux": 0.05 * burst[None, :], "uy": 0.02 * burst[None, :],
              "u_mode": "additive", "p_mask": air, "p": np.zeros((1, kgrid.Nt)), "p_mode": "dirichlet"}
    mask = np.zeros((Nx, Ny), dtype=bool)
    mask[::7, ::5] = True
    medium = {"sound_speed": c, "density": rho, "alpha_coeff": alpha}
    return kgrid, medium, source, {"mask": mask, "record": RECORD}


def _cart_case():
    N, dx = 64, 1e-4
    kgrid = KGrid(N, dx, N + 8, dx)
    kgrid.make_time(1500.0, cfl=0.3)
    kgrid.set_time(100, kgrid.dt)
    t = np.arange(kgrid.Nt) * kgrid.dt
    p0 = np.zeros((N, N + 8))
    p0[30:34, 30:36] = 1e5
    line = np.zeros((N, N + 8), dtype=bool)
    line[12, 20:50] = True
    burst = np.sin(2 * np.pi * 1e6 * t) * (t < 3e-6)
    c = np.full((N, N + 8), 1500.0)
    c[40:, :] = 2000.0
    mask = np.zeros((N, N + 8), dtype=bool)
    mask[::5, ::6] = True
    source = {"p0": p0, "u_mask": line, "ux": 0.05 * burst[None, :], "u_mode": "additive"}
    return kgrid, {"sound_speed": c, "density": 1000.0}, source, {"mask": mask, "record": RECORD}


def _cart_sources_case():
    """Additive pressure source with one signal, velocity source with one signal per point."""
    kgrid, medium, source, sensor = _cart_case()
    t = np.arange(kgrid.Nt) * kgrid.dt
    disc = np.zeros(source["u_mask"].shape, dtype=bool)
    disc[20:24, 50:54] = True
    burst = np.sin(2 * np.pi * 1e6 * t) * (t < 3e-6)
    n_u = int(source["u_mask"].sum())
    gains = np.linspace(0.5, 1.5, n_u)[:, None]
    source = {"p_mask": disc, "p": 1e4 * burst[None, :], "p_mode": "additive",
              "u_mask": source["u_mask"], "ux": 0.05 * gains * burst[None, :], "u_mode": "additive"}
    return kgrid, medium, source, sensor


SWITCHES = {"AXIAL_FFT_FIRST": radial, "COMPILE_STEP": solver2d, "PRECOMPUTED_SOURCE_CORRECTION": solver2d}


def _run(solver, case, backend, switch, optimised, monkeypatch):
    monkeypatch.setattr(SWITCHES[switch], switch, optimised)
    kgrid, medium, source, sensor = case()
    return solver(kgrid, medium, source, sensor, backend=backend, pml_size=10)


@pytest.mark.parametrize("solver, case", [(kspace_first_order_as, _as_case), (kspace_first_order_2d, _cart_case),
                                           (kspace_first_order_2d, _cart_sources_case)],
                         ids=["axisymmetric", "cartesian", "cartesian-sources"])
@pytest.mark.parametrize("switch", sorted(SWITCHES))
def test_optimised_step_reproduces_the_reference_path(switch, solver, case, backend_name, monkeypatch):
    ref = _run(solver, case, backend_name, switch, False, monkeypatch)
    new = _run(solver, case, backend_name, switch, True, monkeypatch)
    assert sorted(ref) == sorted(new)
    worst = 0.0
    for key in ref:
        a, b = np.asarray(ref[key], dtype=float), np.asarray(new[key], dtype=float)
        e = np.abs(a - b).max() / np.abs(a).max()
        worst = max(worst, e)
        assert e < TOL[backend_name], (key, e)
    print(f"{switch} {solver.__name__} {backend_name}: worst e_inf optimised vs reference = {worst:.1e}")

