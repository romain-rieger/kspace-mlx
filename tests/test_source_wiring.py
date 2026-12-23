"""Phase 6c: fitted source in the production case (docs/progress/phase-6c.md)."""

import numpy as np

from examples.sylgard_absorber import rayleigh, source_fit

C, RHO, F0 = 1488.0, 998.0, 1e6


def test_t1_soft_baffle_uniform_disc_on_axis():
    a, U = 14.0e-3, 0.1
    z = np.linspace(10e-3, 250e-3, 481)
    p = rayleigh.pressure(source_fit.tapered_disc(a, 0.0), a, 0 * z, z, F0, C, RHO, U, n_r=256, baffle="soft")
    k = 2 * np.pi * F0 / C
    s = np.hypot(z, a)
    p_th = RHO * C * U * (np.exp(-1j * k * z) - z / s * np.exp(-1j * k * s))
    assert np.max(np.abs(p - p_th)) / (RHO * C * U) < 1e-4
