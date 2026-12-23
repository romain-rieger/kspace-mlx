"""CW run of the fitted source with the axisymmetric k-space solver, in water (phase 6b).

Mass source of plane-wave amplitude rho c U w(r) on one axial layer (baffled planar source,
Phase 4 AS2), ramped sine, amplitude at f0 by least squares over the last 3 periods.
"""

import numpy as np

from kspace_mlx.grid import KGrid
from kspace_mlx.solver_as import kspace_first_order_as

from . import source_fit
from .case import fft_friendly_size


def on_axis(a, delta, W, f0, c, rho, dx, z_max, r_extent=30e-3, cfl=0.3, pml=20, backend="mlx", kind="pressure"):
    """(z [m], pressure amplitude [Pa]) on the axis, z from dx to z_max.

    ``kind="velocity"``: one ``ux`` signal U w(r) per point (the piston of the production case)
    instead of the mass source.
    """
    i_src = 10
    Nx = fft_friendly_size(int(np.ceil(z_max / dx)) + i_src + 1, 2 * pml)
    Ny = fft_friendly_size(int(np.ceil(r_extent / dx)), pml)
    kgrid = KGrid(Nx, dx, Ny, dx)
    kgrid.make_time(c, cfl=cfl)
    # longest path: from the far edge of the source to z_max, then 8 periods (ramp included)
    t_end = np.hypot(z_max, a + delta / 2) / c + 8 / f0
    kgrid.set_time(int(np.ceil(t_end / kgrid.dt)) + 1, kgrid.dt)
    t = np.arange(kgrid.Nt) * kgrid.dt
    ramp = 0.5 * (1 - np.cos(np.pi * np.clip(t * f0 / 3, 0, 1)))

    r = np.arange(Ny) * dx
    weight = source_fit.tapered_disc(a, delta)(r)
    n = int(np.flatnonzero(weight > 0).max()) + 1
    mask = np.zeros((Nx, Ny), dtype=bool)
    mask[i_src, :n] = True
    U = source_fit.velocity_for_power(W, a, delta, c, rho)
    signals = U * weight[:n, None] * (ramp * np.sin(2 * np.pi * f0 * t))[None, :]
    if kind == "velocity":
        source = {"u_mask": mask, "ux": signals}
    elif kind == "pressure":
        source = {"p_mask": mask, "p": rho * c * signals}
    else:
        raise ValueError(f"kind must be 'pressure' or 'velocity', got {kind!r}")
    axis = np.zeros((Nx, Ny), dtype=bool)
    axis[i_src + 1 : i_src + 1 + int(round(z_max / dx)), 0] = True

    p = kspace_first_order_as(
        kgrid, {"sound_speed": c, "density": rho}, source,
        {"mask": axis}, pml_inside=False, pml_size=pml, backend=backend,
    )["p"].astype(float)
    sel = t > t[-1] - 3 / f0
    M = np.stack([np.sin(2 * np.pi * f0 * t[sel]), np.cos(2 * np.pi * f0 * t[sel])], axis=1)
    coef, *_ = np.linalg.lstsq(M, p[:, sel].T, rcond=None)
    return np.arange(1, p.shape[0] + 1) * dx, np.hypot(*coef)
