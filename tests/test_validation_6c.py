"""Phase 6c, V1b: tapered velocity source in the k-space solver vs the soft-baffle integral.

The production case drives the piston with one ``ux`` signal per point (``u_mode='additive'``).
Metric: max |p - p_th| / max p_th on the axis for z from 10 to 60 mm (phase-6c.md; tolerance confirmed 2026-12-23).
"""

import numpy as np
import pytest

from examples.sylgard_absorber import kspace_check, rayleigh, source_fit

C, RHO, F0 = 1488.0, 998.0, 1e6


@pytest.mark.validation
@pytest.mark.gpu
def test_v1b_tapered_velocity_source_against_soft_baffle():
    a, delta, W = 14.0e-3, 2.5e-3, 3.58
    z, p = kspace_check.on_axis(a, delta, W, F0, C, RHO, dx=0.15e-3, z_max=60e-3, backend="mlx", kind="velocity")
    sel = z >= 10e-3
    U = source_fit.velocity_for_power(W, a, delta, C, RHO)
    p_th = np.abs(rayleigh.pressure(source_fit.tapered_disc(a, delta), a + delta / 2, 0 * z[sel], z[sel], F0, C, RHO,
                                    U, n_r=192, baffle="soft"))
    err = np.max(np.abs(p[sel] - p_th)) / p_th.max()
    print(f"V1b: max error {err:.2e}")
    assert err < 3e-2
