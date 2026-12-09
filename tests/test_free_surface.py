"""Free surface (Dirichlet p = 0 on an "air" half-space) vs the image method (Phase 3, C4c analytical part).

A pressure-release plane reflects with R = -1 at any incidence. The reflected field
is isolated as p_free_surface - p_free_field and compared with the free field at the
mirror point of the sensor (method of images): p_ref(P) = -p_free(P'). Finite steered
ux line array (as in the target case: velocity source + Dirichlet air), 3-cycle burst,
normal and 30 deg incidence.
Metrics (phase-3.md, V4c): |R + 1| with R the signed peak ratio, tolerance 1e-2 (to be
confirmed by Romain); position of the effective reflecting plane, from the lag of the
cross-correlation, reported and checked to lie within the cell before the first air cell.
"""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d

C, RHO, F0, DX = 1500.0, 1000.0, 1e6, 1e-4
N, XS, XSURF, XP, YC = 448, 60, 300, 200, 120


def image_check(theta_deg, backend="numpy"):
    th = np.deg2rad(theta_deg)
    kgrid = KGrid(N, DX, N, DX)
    kgrid.make_time(C, cfl=0.3)
    path = (2 * XSURF - XS - XP) / np.cos(th) * DX
    kgrid.set_time(int((path / C + 8 / F0) / kgrid.dt), kgrid.dt)
    nb = int(round(3 / F0 / kgrid.dt))
    t = np.arange(kgrid.Nt) * kgrid.dt
    iy = np.arange(YC - 40, YC + 41)
    u_mask = np.zeros((N, N), dtype=bool)
    u_mask[XS, iy] = True
    ux = np.zeros((iy.size, kgrid.Nt))
    for k, y in enumerate(iy):
        tt = t - (y - iy[0]) * DX * np.sin(th) / C
        on = (tt >= 0) & (tt < nb * kgrid.dt)
        env = np.interp(tt[on], np.arange(nb) * kgrid.dt, np.hanning(nb))
        ux[k, on] = 0.05 * np.sin(2 * np.pi * F0 * tt[on]) * env
    # sensor P on the specular reflected ray, P' its mirror image beyond the surface
    yp = int(round(YC + (2 * XSURF - XS - XP) * np.tan(th)))
    sensor = np.zeros((N, N), dtype=bool)
    sensor[XP, yp] = sensor[2 * XSURF - XP, yp] = True
    air = np.zeros((N, N), dtype=bool)
    air[XSURF:] = True
    src = {"u_mask": u_mask, "ux": ux, "u_mode": "additive"}
    medium = {"sound_speed": C, "density": RHO}
    kw = dict(backend=backend, pml_size=20)
    p_fs = kspace_first_order_2d(
        kgrid, medium, {**src, "p_mask": air, "p": np.zeros((1, kgrid.Nt)), "p_mode": "dirichlet"},
        {"mask": sensor}, **kw)["p"]
    p_ff = kspace_first_order_2d(kgrid, medium, src, {"mask": sensor}, **kw)["p"]
    ref = (p_fs[0] - p_ff[0]).astype(float)  # rows in column-major mask order: P, then P'
    img = p_ff[1].astype(float)
    xc = np.correlate(ref, img, "full")
    i = np.argmax(np.abs(xc))
    R = np.sign(xc[i]) * np.abs(ref).max() / np.abs(img).max()
    lag = (i - (img.size - 1)) * kgrid.dt
    plane = XSURF + lag * C / (2 * np.cos(th)) / DX
    return R, plane


@pytest.mark.validation
@pytest.mark.parametrize("theta", [0, 30])
def test_free_surface_reflects_with_minus_one(theta):
    R, plane = image_check(theta)
    print(f"C4c image method, {theta} deg: R = {R:+.5f}, |R+1| = {abs(R + 1):.2e}, "
          f"reflecting plane at x = {plane:.3f} (first air cell {XSURF})")
    assert abs(R + 1) < 1e-2
    assert XSURF - 1 < plane <= XSURF
