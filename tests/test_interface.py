"""Sharp water / PDMS-like interface at normal incidence vs plane-wave theory (Phase 3, A4).

Quasi-1D grid (periodic along y), full-width pressure line source, Hann-windowed
burst. Incident and reflected pulses recorded at x_a (layer 1), transmitted at x_b
(layer 2). Theory: R = (Z2 - Z1)/(Z2 + Z1), T = 2 Z2/(Z1 + Z2).
Metric (phase-3.md): peak amplitudes of the separated pulses, max|p| of each
pulse, signed by the correlation with the incident pulse. Tolerance 1e-2
(to be confirmed by Romain).
Finding: the scheme's R at a sharp interface is biased by O((k dx)^2): +0.009 at
1 MHz (15 points per wavelength in water), +0.002 at 0.5 MHz; T is within 4e-4.
k-Wave has the same bias (C4 matches k-Wave to 1e-13).
"""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d

C1, R1, C2, R2 = 1500.0, 1000.0, 1030.0, 1050.0
Z1, Z2 = R1 * C1, R2 * C2
R_TH, T_TH = (Z2 - Z1) / (Z2 + Z1), 2 * Z2 / (Z1 + Z2)
NX, NY, DX = 1024, 8, 1e-4
IX_I, XS, XA, XB = 600, 200, 400, 800


def coefficients(f0, n_cycles=3, backend="numpy"):
    kgrid = KGrid(NX, DX, NY, DX)
    kgrid.make_time(C1, cfl=0.3)
    kgrid.set_time(3000, kgrid.dt)
    c = np.full((NX, NY), C1)
    c[IX_I:] = C2
    rho = np.full((NX, NY), R1)
    rho[IX_I:] = R2
    nb = int(round(n_cycles / f0 / kgrid.dt))
    sig = np.sin(2 * np.pi * f0 * np.arange(nb) * kgrid.dt) * np.hanning(nb)
    line = np.zeros((NX, NY), dtype=bool)
    line[XS] = True
    sensor = np.zeros((NX, NY), dtype=bool)
    sensor[[XA, XB], NY // 2] = True
    pa, pb = kspace_first_order_2d(
        kgrid, {"sound_speed": c, "density": rho}, {"p_mask": line, "p": 1e5 * sig[None, :]},
        {"mask": sensor}, backend=backend, pml_size=(20, 0), pml_alpha=(2.0, 0.0),
    )["p"].astype(float)
    t = np.arange(kgrid.Nt) * kgrid.dt
    T = nb * kgrid.dt

    def pulse(p, t0):
        sel = (t >= t0 - 0.2 * T) & (t <= t0 + 1.2 * T)
        return p[sel]

    inc = pulse(pa, (XA - XS) * DX / C1)
    ref = pulse(pa, (2 * IX_I - XS - XA) * DX / C1)
    tr = pulse(pb, (IX_I - XS) * DX / C1 + (XB - IX_I) * DX / C2)

    def signed_peak_ratio(x):
        lag = np.argmax(np.abs(np.correlate(x, inc, "full")))
        sign = np.sign(np.correlate(x, inc, "full")[lag])
        return sign * np.abs(x).max() / np.abs(inc).max()

    return signed_peak_ratio(ref), signed_peak_ratio(tr)


def test_reflection_transmission_at_normal_incidence():
    """A4 at 1 MHz (15 points per wavelength in water, 10 in layer 2)."""
    R, T = coefficients(1e6)
    print(f"A4 1 MHz: R = {R:+.5f} (theory {R_TH:+.5f}), T = {T:+.5f} (theory {T_TH:+.5f})")
    assert abs(R - R_TH) < 1e-2
    assert abs(T - T_TH) < 1e-2


def test_reflection_bias_decreases_as_k_dx_squared():
    """The bias on R at a sharp interface is O((k dx)^2): halving f divides it by about 4."""
    e1 = abs(coefficients(1e6)[0] - R_TH)
    e05 = abs(coefficients(0.5e6)[0] - R_TH)
    print(f"A4 bias: |R - R_th| = {e1:.2e} (1 MHz), {e05:.2e} (0.5 MHz), ratio {e1 / e05:.2f}")
    assert 3 < e1 / e05 < 5.5
