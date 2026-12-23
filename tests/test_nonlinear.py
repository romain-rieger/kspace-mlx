"""Phase 7: nonlinearity, medium.BonA (docs/formulation.md §1, §7).

A6: nonlinear plane wave before the shock vs the Fubini solution
p_n / P0 = 2 J_n(n sigma) / (n sigma), sigma = beta w P0 x / (rho0 c0^3), beta = 1 + B/2A.
"""

import numpy as np
import pytest
from scipy.special import jv

from kspace_mlx.grid import KGrid
from kspace_mlx.medium import prepare_medium
from kspace_mlx.solver2d import kspace_first_order_2d

C0, RHO0, F0, P0, BON_A = 1500.0, 1000.0, 1e6, 5e6, 5.0


def test_m7_bona():
    base = {"sound_speed": C0, "density": RHO0}
    assert prepare_medium(base, (8, 6)).BonA is None
    assert prepare_medium({**base, "BonA": 0}, (8, 6)).BonA == 0
    assert prepare_medium({**base, "BonA": np.full((8, 6), 5.0)}, (8, 6)).extended(2, 3).BonA.shape == (12, 12)
    with pytest.raises(ValueError, match="BonA"):
        prepare_medium({**base, "BonA": np.ones((3, 3))}, (8, 6))


@pytest.mark.parametrize("backend", ["numpy", pytest.param("mlx", marks=pytest.mark.gpu)])
def test_a6_fubini(backend):
    dx, Nx, Ny, i_src = 37.5e-6, 768, 4, 60
    kgrid = KGrid(Nx, dx, Ny, dx)
    dt = 0.1 * dx / C0
    sigma = np.array([0.2, 0.4, 0.6])
    x_shock = RHO0 * C0**3 / ((1 + BON_A / 2) * 2 * np.pi * F0 * P0)
    cols = i_src + np.rint(sigma * x_shock / dx).astype(int)
    sigma = (cols - i_src) * dx / x_shock
    Nt = int(((cols[-1] - i_src) * dx / C0 + 9 / F0) / dt)
    kgrid.set_time(Nt, dt)
    t = np.arange(Nt) * dt
    ramp = 0.5 * (1 - np.cos(np.pi * np.clip(t * F0 / 3, 0, 1)))
    p_mask, mask = np.zeros((Nx, Ny), dtype=bool), np.zeros((Nx, Ny), dtype=bool)
    p_mask[i_src, :] = True
    mask[cols, 0] = True
    p = kspace_first_order_2d(
        kgrid, {"sound_speed": C0, "density": RHO0, "BonA": BON_A},
        {"p_mask": p_mask, "p": (P0 * ramp * np.sin(2 * np.pi * F0 * t))[None, :]}, {"mask": mask},
        pml_size=(40, 0), backend=backend,
    )["p"].astype(float)
    sel = t > t[-1] - 3 / F0
    n = np.arange(1, 4)
    M = np.concatenate([np.ones((1, sel.sum()))] + [np.stack([np.sin(2 * np.pi * m * F0 * t[sel]),
                                                              np.cos(2 * np.pi * m * F0 * t[sel])])
                                                    for m in range(1, 6)]).T
    coef, *_ = np.linalg.lstsq(M, p[:, sel].T, rcond=None)
    amp = np.hypot(coef[1::2], coef[2::2])[:3] / P0  # (harmonic, sensor)
    th = 2 * jv(n[:, None], n[:, None] * sigma) / (n[:, None] * sigma)
    err = np.abs(amp - th).max(axis=1)
    print(f"A6 {backend}: max error of harmonics 1-3: {err[0]:.2e}, {err[1]:.2e}, {err[2]:.2e}")
    assert err.max() < 2e-2


def test_review_dirichlet_pressure_with_bona():
    """Review (Phase 7): a Dirichlet source imposes the density s / c0^2, so that the nonlinear
    equation of state adds (B/2A) s^2 / (rho0 c0^2) to s (as in k-Wave; zero on a free surface)."""
    kgrid = KGrid(32, 1e-4, 32, 1e-4)
    kgrid.set_time(1, 1e-8)
    mask = np.zeros((32, 32), dtype=bool)
    mask[10, 10] = True
    s = 2e6
    p = kspace_first_order_2d(kgrid, {"sound_speed": C0, "density": RHO0, "BonA": 7.0},
                              {"p_mask": mask, "p": np.full((1, 1), s), "p_mode": "dirichlet"},
                              {"mask": mask}, pml_size=4)["p"]
    # rho_x = rho_y = s / (2 c0^2) is written into both split densities: their sum is s / c0^2
    np.testing.assert_allclose(p[0, 0], s + 7.0 / 2 * s**2 / (RHO0 * C0**2), rtol=1e-12)
