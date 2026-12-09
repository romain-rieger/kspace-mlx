"""Baffled circular piston: on-axis CW field vs the exact solution (Phase 4, AS2).

A pressure (mass) source on a disc of radius a is a monopole layer: in the forward
half-space it radiates the field of a rigid piston in an infinite baffle (Rayleigh
integral), with the plane-wave amplitude P0 of the source (Phase 2, A1: a full-width
layer radiates p = s on both sides). On the axis (Kinsler et al., Fundamentals of
Acoustics, §7.4): |p(z)| = 2 P0 |sin(k (sqrt(z^2 + a^2) - z) / 2)|.
Mask r_j <= N_a dr: effective radius a_eff = (N_a + 1/2) dr (each radial point stands for
the annulus [r_j - dr/2, r_j + dr/2]). Metric (phase-4.md, AS2): max |p - p_th| / (2 P0)
for z in [0.5, 4] a^2/lambda; tolerance 2e-2 (to be confirmed by Romain).
"""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.solver_as import kspace_first_order_as

C, RHO, F0, DX = 1500.0, 1000.0, 1e6, 1e-4
N_A = 30
A_EFF = (N_A + 0.5) * DX
NX, NY, X_SRC = 320, 128, 20


def on_axis_amplitude(backend="numpy"):
    kgrid = KGrid(NX, DX, NY, DX)
    kgrid.make_time(C, cfl=0.3)
    kgrid.set_time(int(round(23e-6 / kgrid.dt)), kgrid.dt)
    t = np.arange(kgrid.Nt) * kgrid.dt
    ramp = np.clip(t / 3e-6, 0, 1)
    ramp = 0.5 * (1 - np.cos(np.pi * ramp))
    P0 = 1e5
    disc = np.zeros((NX, NY), dtype=bool)
    disc[X_SRC, : N_A + 1] = True
    axis = np.zeros((NX, NY), dtype=bool)
    axis[X_SRC + 1 :, 0] = True
    p = kspace_first_order_as(
        kgrid, {"sound_speed": C, "density": RHO},
        {"p_mask": disc, "p": P0 * ramp * np.sin(2 * np.pi * F0 * t)[None, :]},
        {"mask": axis}, pml_inside=False, pml_size=20, backend=backend,
    )["p"].astype(float)
    # amplitude at f0 by least squares over the last 3 periods (steady state)
    sel = t > t[-1] - 3 / F0
    M = np.stack([np.sin(2 * np.pi * F0 * t[sel]), np.cos(2 * np.pi * F0 * t[sel])], axis=1)
    coef, *_ = np.linalg.lstsq(M, p[:, sel].T, rcond=None)
    z = np.arange(1, NX - X_SRC) * DX
    return z, np.hypot(*coef), P0


def test_on_axis_field_of_a_baffled_piston():
    z, amp, P0 = on_axis_amplitude()
    k = 2 * np.pi * F0 / C
    p_th = 2 * P0 * np.abs(np.sin(k * (np.sqrt(z**2 + A_EFF**2) - z) / 2))
    near = A_EFF**2 / (C / F0)
    sel = (z >= 0.5 * near) & (z <= 4 * near)
    err = np.abs(amp[sel] - p_th[sel]) / (2 * P0)
    print(f"AS2: max error {err.max():.2e} at z = {z[sel][err.argmax()] * 1e3:.1f} mm "
          f"(z in [{0.5 * near * 1e3:.1f}, {4 * near * 1e3:.1f}] mm); last maximum {amp[sel].max() / (2 * P0):.4f} x 2 P0")
    assert err.max() < 2e-2
