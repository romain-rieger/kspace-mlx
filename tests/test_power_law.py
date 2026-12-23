"""Phase 7: power-law absorption alpha = alpha0 omega^y (docs/formulation.md §6.2).

M7: medium checks and coefficients. A5a / A5d: plane-wave attenuation and phase speed vs
the dispersion relation of the fractional-Laplacian model (Treeby & Cox, JASA 127(5), 2010);
reference agreed by Romain, 2026-12-23 (phase-7.md §3).
"""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.medium import db2neper, prepare_medium
from kspace_mlx.solver2d import kspace_first_order_2d

C0, RHO0, SHAPE = 1500.0, 1000.0, (8, 6)
BASE = {"sound_speed": C0, "density": RHO0, "alpha_coeff": 2.0, "alpha_power": 1.5}


def test_m7_coefficients():
    m = prepare_medium(BASE, SHAPE)
    a0 = db2neper(2.0, 1.5)
    np.testing.assert_allclose(m.tau, -2 * a0 * C0**0.5, rtol=1e-12)
    np.testing.assert_allclose(m.eta, 2 * a0 * C0**1.5 * np.tan(np.pi * 1.5 / 2), rtol=1e-12)
    assert prepare_medium({**BASE, "alpha_mode": "no_absorption"}, SHAPE).tau == 0
    assert prepare_medium({**BASE, "alpha_mode": "no_dispersion"}, SHAPE).eta == 0
    assert prepare_medium({**BASE, "alpha_power": 1.0, "alpha_mode": "no_dispersion"}, SHAPE).eta == 0
    s = prepare_medium({**BASE, "alpha_sign": [-1, 1]}, SHAPE)
    np.testing.assert_allclose([s.tau, s.eta], [-m.tau, m.eta], rtol=1e-15)


@pytest.mark.parametrize("change, match", [
    ({"alpha_power": 1.0}, "alpha_power = 1"),
    ({"alpha_power": 3.0}, "between 0 and 3"),
    ({"alpha_power": None}, "alpha_power"),
    ({"alpha_coeff": None}, "alpha_coeff"),
    ({"alpha_mode": "dispersionless"}, "alpha_mode"),
    ({"alpha_filter": np.ones((3, 3))}, "alpha_filter"),
])
def test_m7_input_errors(change, match):
    medium = {k: v for k, v in {**BASE, **change}.items() if v is not None}
    with pytest.raises(ValueError, match=match):
        prepare_medium(medium, SHAPE)


def _plane_wave(alpha_db, y, backend):
    """(f [Hz], attenuation [Np/m], phase speed [m/s]) between two sensors 20 mm apart, 0.5-2 MHz."""
    dx, Nx, Ny = 0.1e-3, 768, 4
    kgrid = KGrid(Nx, dx, Ny, dx)
    dt = 0.1 * dx / C0
    Nt = int(28e-6 / dt)
    kgrid.set_time(Nt, dt)
    t = np.arange(Nt) * dt
    p_mask, mask = np.zeros((Nx, Ny), dtype=bool), np.zeros((Nx, Ny), dtype=bool)
    p_mask[60, :] = True
    mask[[150, 350], 0] = True
    p = kspace_first_order_2d(
        kgrid, {"sound_speed": C0, "density": RHO0, "alpha_coeff": alpha_db, "alpha_power": y},
        {"p_mask": p_mask, "p": np.exp(-(((t - 1.5e-6) / 0.25e-6) ** 2))[None, :]}, {"mask": mask},
        pml_size=(40, 0), backend=backend,
    )["p"].astype(float)
    n = 1 << 16
    P = np.fft.rfft(p, n, axis=1)
    f = np.fft.rfftfreq(n, dt)
    d = 200 * dx
    ratio = P[1] / P[0]
    hi = f <= 2e6
    f, ratio = f[hi], ratio[hi]
    k = -np.unwrap(np.angle(ratio)) / d
    sel = f >= 0.5e6
    return f[sel], -np.log(np.abs(ratio[sel])) / d, 2 * np.pi * f[sel] / k[sel]


def _model_relation(w, a0, y):
    """(attenuation [Np/m], phase speed [m/s]) of the continuous operator model (§6.2):
    w^2 = c0^2 k^2 (1 + i w tau k^(y-2) - eta k^(y-1)), solved for the complex k by fixed point.
    It follows a0 w^y and the Kramers-Kronig speed to first order in a0 w^(y-1) c0 only.
    """
    tau, eta = -2 * a0 * C0 ** (y - 1), 2 * a0 * C0**y * np.tan(np.pi * y / 2)
    k = (w / C0).astype(complex)
    for _ in range(60):
        k = w / C0 / np.sqrt(1 + 1j * w * tau * k ** (y - 2) - eta * k ** (y - 1))
    return k.imag, w / k.real


@pytest.mark.parametrize("backend", ["numpy", pytest.param("mlx", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("y, alpha_db", [(1.5, 2.0), (1.1, 0.75)])
def test_a5_attenuation_and_dispersion(y, alpha_db, backend):
    f, alpha, c = _plane_wave(alpha_db, y, backend)
    alpha_th, c_th = _model_relation(2 * np.pi * f, db2neper(alpha_db, y), y)
    err_a = np.max(np.abs(alpha / alpha_th - 1))
    err_c = np.max(np.abs(c / c_th - 1))
    print(f"A5 y={y} {backend}: attenuation {err_a:.2e}, speed {err_c:.2e}")
    assert err_a < 2e-2
    assert err_c < 1e-3


@pytest.mark.parametrize("change", [{"alpha_sign": [1, -1]}, {"alpha_mode": "no_dispersion"},
                                    {"alpha_filter": np.ones(SHAPE)}])
def test_review_absorption_option_without_absorption_warns(change):
    """Review (Phase 7): k-Wave ignores these fields without alpha_coeff / alpha_power; say so."""
    with pytest.warns(UserWarning, match="no absorption"):
        m = prepare_medium({"sound_speed": C0, "density": RHO0, **change}, SHAPE)
    assert m.tau is None


def test_review_dirichlet_warning_names_the_absorption_term():
    """Review (Phase 7): the warning holds for both absorption models."""
    kgrid = KGrid(32, 1e-4, 32, 1e-4)
    kgrid.set_time(2, 1e-8)
    mask = np.zeros((32, 32), dtype=bool)
    mask[10, 10] = True
    with pytest.warns(UserWarning, match="absorption term"):
        kspace_first_order_2d(kgrid, BASE, {"p_mask": mask, "p": np.ones((1, 2)), "p_mode": "dirichlet"},
                              {"mask": mask}, pml_size=4)
