"""Acoustic energy conservation in the axisymmetric scheme (Phase 4, E1).

Lossless homogeneous medium, smoothed p0, run stopped before the wave reaches the PML.
Discrete energy of the staggered leapfrog scheme (each field at its own grid points,
cylindrical weights 2 pi r dr dx; the axis point stands for a disc of radius dr/2):
    E(n) = sum w p^n^2 / (2 rho c^2) + (rho / 2) sum w u^{n-1/2} . u^{n+1/2}.
For the Cartesian k-space scheme this quantity is exactly invariant (the staggered
derivatives are adjoint); in the axisymmetric scheme it measures how well the radial
gradient and divergence are adjoint in the r-weighted inner product.

Decision of Romain (2026-12-09, phase-4.md §3): the asserted case uses a ring source off
the axis (r = 60 dr). A source on the axis loses about 1.5e-2 of its energy in the first
steps (same scheme as kspaceFirstOrderAS, AS1 to 1e-10); that case is measured and
reported, without a pass threshold.
Metric: max |E(n) - E(0)| / E(0); tolerance 1e-3 (to be confirmed by Romain).
"""

import numpy as np

from kspace_mlx.grid import KGrid
from kspace_mlx.solver_as import kspace_first_order_as

C, RHO, DX = 1500.0, 1000.0, 1e-4
NX, NY, PML, X0 = 192, 128, 20, 96


def energy_history(r_src, half_width):
    """Energy history for a smoothed p0 disc (r_src = 0) or ring centred at (X0, r_src)."""
    kgrid = KGrid(NX, DX, NY, DX)
    kgrid.make_time(C, cfl=0.3)
    reach = min(X0 - PML, NY - PML - r_src) - half_width - 9  # cells before the PML
    kgrid.set_time(int(reach * DX / C / kgrid.dt), kgrid.dt)
    gx, gy = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    p0 = 1e5 * ((gx - X0) ** 2 + (gy - r_src) ** 2 <= half_width**2)
    out = kspace_first_order_as(
        kgrid, {"sound_speed": C, "density": RHO}, {"p0": p0.astype(float)},
        {"mask": np.ones((NX, NY), dtype=bool), "record": ("p", "u")}, pml_size=PML,
    )
    shape = lambda a: a.reshape(NY, NX, -1).transpose(1, 0, 2)  # noqa: E731  (column-major points)
    p, ux, uy = shape(out["p"]), shape(out["ux"]), shape(out["uy"])
    r = np.arange(NY) * DX
    w_node = 2 * np.pi * np.where(r > 0, r, DX / 8) * DX * DX  # axis: disc of radius dr/2
    w_sg = 2 * np.pi * (r + DX / 2) * DX * DX
    potential = np.einsum("j,ijn->n", w_node, p**2) / (2 * RHO * C**2)
    kinetic = 0.5 * RHO * (np.einsum("j,ijn->n", w_node, ux[:, :, :-1] * ux[:, :, 1:])
                           + np.einsum("j,ijn->n", w_sg, uy[:, :, :-1] * uy[:, :, 1:]))
    return potential[:-1] + kinetic


def drift(E):
    return np.max(np.abs(E - E[0])) / E[0]


def test_energy_is_conserved_for_a_ring_off_the_axis():
    E = energy_history(r_src=60, half_width=3)
    print(f"E1 ring r = 60 dr: {E.size} steps, max |E - E0| / E0 = {drift(E):.2e}")
    assert drift(E) < 1e-3


def test_energy_drift_for_a_disc_on_the_axis_is_reported():
    """Measurement only (no threshold): documents the near-axis behaviour of the scheme."""
    E = energy_history(r_src=0, half_width=4)
    print(f"E1 disc on the axis: {E.size} steps, max |E - E0| / E0 = {drift(E):.2e}, "
          f"E_end / E0 - 1 = {E[-1] / E[0] - 1:.2e}")
    assert np.all(np.isfinite(E))
