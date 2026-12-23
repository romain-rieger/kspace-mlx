"""Phase 6b, V1: tapered source in the k-space solver vs the Rayleigh integral.

A mass (pressure) source of plane-wave amplitude rho c U w(r) on one axial layer is the
baffled planar source of velocity U w(r) (Phase 4, AS2). Metric: max |p - p_th| / max p_th
on the axis for z from 10 to 60 mm (phase-6b.md; tolerance to be confirmed by Romain).
"""

import numpy as np
import pytest

from examples.sylgard_absorber import kspace_check, source_fit

C, RHO, F0 = 1488.0, 998.0, 1e6


@pytest.mark.validation
@pytest.mark.gpu
def test_v1_tapered_source_against_rayleigh():
    a, delta, W = 14.0e-3, 2.5e-3, 3.58
    z, p = kspace_check.on_axis(a, delta, W, F0, C, RHO, dx=0.15e-3, z_max=60e-3, backend="mlx")
    sel = z >= 10e-3
    p_th = np.abs(source_fit.source_field(a, delta, W, 0 * z[sel], z[sel], F0, C, RHO, n_r=192))
    err = np.max(np.abs(p[sel] - p_th)) / p_th.max()
    print(f"V1: max error {err:.2e}")
    assert err < 3e-2
