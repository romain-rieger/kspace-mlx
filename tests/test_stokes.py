"""Stokes absorption: plane wave vs the exact dispersion relation of the model (Phase 3, H4).

Model (docs/formulation.md §6.1): p = c0^2 (rho + tau rho0 div u), tau = -2 alpha0 c0.
Reference (decision of Romain, 2026-12-08, phase-3.md §3): the dispersion relation of
the discrete scheme, not of the continuous model. With z = exp(-i w dt) and the
staggered updates u^{n+1/2}, rho^{n+1}, p^{n+1} = c0^2 (rho^{n+1} + tau rho0 div u^{n+1/2}):

    4 sin^2(w dt / 2) = (c0 k kappa dt)^2 A,   A = 1 - tau (1 - exp(i w dt)) / dt,

i.e. k = (2 / (c0 dt)) arcsin(sin(w dt / 2) / sqrt(A)). Lossless: w = c0 k exactly;
dt -> 0: A -> 1 + i w tau, the continuous model k = (w / c0) (1 - 2 i alpha0 c0 w)^(-1/2).
The scheme's phase speed differs from the continuous model by about alpha c0 dt / 2
(2.3e-4 here), its attenuation by less than 2e-3 (see test_continuous_model_deviation)
Measurement: line source (full width, periodic along y), two sensors at distance d
downstream; the ratio of their spectra at f is exp(i k(w) d) for any source signal.
Tolerances (phase-3.md, to be confirmed by Romain): 1e-2 on alpha(f), 1e-4 on c(f).
"""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.medium import db2neper
from kspace_mlx.solver2d import kspace_first_order_2d

C0, RHO0, F0 = 1500.0, 1000.0, 1e6
ALPHA_DB = 2.0  # dB/(MHz^2 cm): 2 dB/cm at 1 MHz


CFL = 0.2
DT = CFL * 1e-4 / C0  # KGrid.make_time with dx = dy = 1e-4 m


def discrete_wavenumber(w, alpha0, dt, c0=C0):
    """Complex wavenumber of the discrete scheme for a real angular frequency w."""
    tau = -2 * alpha0 * c0
    A = 1 - tau * (1 - np.exp(1j * w * dt)) / dt
    return 2 / (c0 * dt) * np.arcsin(np.sin(w * dt / 2) / np.sqrt(A))


def continuous_wavenumber(w, alpha0, c0=C0):
    return (w / c0) / np.sqrt(1 - 2j * alpha0 * c0 * w)


def _transfer(backend, alpha_db, d_cells=100):
    Nx, Ny, dx = 512, 8, 1e-4
    kgrid = KGrid(Nx, dx, Ny, dx)
    kgrid.make_time(C0, cfl=CFL)
    assert abs(kgrid.dt - DT) < 1e-20
    kgrid.set_time(2400, kgrid.dt)
    nb = int(round(6 / F0 / kgrid.dt))
    t = np.arange(nb) * kgrid.dt
    sig = np.sin(2 * np.pi * F0 * t) * np.hanning(nb)
    line = np.zeros((Nx, Ny), dtype=bool)
    line[60, :] = True
    sensor = np.zeros((Nx, Ny), dtype=bool)
    sensor[[150, 150 + d_cells], 4] = True
    medium = {"sound_speed": C0, "density": RHO0, "alpha_coeff": alpha_db, "alpha_mode": "stokes"}
    out = kspace_first_order_2d(
        kgrid, medium, {"p_mask": line, "p": 1e3 * sig[None, :]}, {"mask": sensor, "record": ("p",)},
        backend=backend, pml_size=(20, 0), pml_alpha=(2.0, 0.0),
    )
    p1, p2 = out["p"].astype(float)
    n = 8 * len(p1)
    f = np.fft.rfftfreq(n, kgrid.dt)
    H = np.fft.rfft(p2, n) / np.fft.rfft(p1, n)
    return f, H, d_cells * dx


@pytest.mark.parametrize("f", [0.8e6, 1.0e6, 1.2e6])
def test_stokes_plane_wave_matches_dispersion_relation(backend_name, f):
    freqs, H, d = _transfer(backend_name, ALPHA_DB)
    i = np.argmin(np.abs(freqs - f))
    w = 2 * np.pi * freqs[i]
    k = discrete_wavenumber(w, db2neper(ALPHA_DB, 2), DT)
    alpha_th, c_th = k.imag, w / k.real
    alpha = -np.log(np.abs(H[i])) / d
    phase = np.unwrap(np.angle(H))[i]
    # numpy's FFT kernel is exp(-i w t): a delay d / c gives the phase -w d / c (unwrapped from f = 0)
    c = -w * d / phase
    print(f"{backend_name} f = {freqs[i] / 1e6:.3f} MHz: alpha {alpha:.4f} Np/m (theory {alpha_th:.4f}), "
          f"c {c:.3f} m/s (theory {c_th:.3f})")
    assert abs(alpha / alpha_th - 1) < 1e-2
    assert abs(c / c_th - 1) < 1e-4


def test_continuous_model_deviation():
    """The discrete relation tends to the continuous one as dt -> 0; at CFL 0.2 the
    phase speeds differ by alpha c0 dt / 2 to within 1 %."""
    w, a0 = 2 * np.pi * F0, db2neper(ALPHA_DB, 2)
    kc = continuous_wavenumber(w, a0)
    for dt, tol in ((DT, None), (DT / 100, 1e-5)):
        kd = discrete_wavenumber(w, a0, dt)
        dc = (w / kd.real) / (w / kc.real) - 1
        if tol is None:
            assert abs(dc / (kc.imag * C0 * dt / 2) - 1) < 1e-2
            assert abs(kd.imag / kc.imag - 1) < 2e-3
        else:
            assert abs(dc) < tol
    assert abs(discrete_wavenumber(w, 0.0, DT) - w / C0) < 1e-9 * w / C0  # lossless: exact
