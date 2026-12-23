"""CW Rayleigh integral of a baffled planar source with a radial velocity profile (phase 6b).

p(r, z) = (j w rho / 2 pi) int_S u(r') exp(-j k R) / R dS  (time convention exp(+j w t)),
R^2 = z^2 + r^2 + r'^2 - 2 r r' cos(phi). Linear, lossless fluid; z > 0.
Reference: Kinsler et al., Fundamentals of Acoustics, 4th ed., ch. 7.
Quadrature: Gauss-Legendre in r' on [0, extent], midpoint rule in phi on [0, pi].
"""

import numpy as np


def pressure(profile, extent, r, z, f0, c, rho, velocity=1.0, n_r=128, n_phi=128, baffle="rigid"):
    """Complex pressure amplitude [Pa] at the points (r, z) [m].

    ``profile(r')`` is the velocity weight, zero beyond ``extent`` [m]; ``velocity`` is the
    amplitude [m/s]. A sharp edge must lie at ``extent`` (the quadrature assumes a smooth
    integrand inside [0, extent]).

    ``baffle="soft"``: second Rayleigh integral, for a source that imposes the pressure
    rho c u on the plane (pressure-release baffle), i.e. a force (velocity-source) layer:
    p = (1/2 pi) int rho c u z (j k + 1/R) exp(-j k R) / R^2 dS.
    """
    if baffle not in ("rigid", "soft"):
        raise ValueError(f"baffle must be 'rigid' or 'soft', got {baffle!r}")
    r, z = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(z, dtype=float))
    k = 2 * np.pi * f0 / c
    x, w = np.polynomial.legendre.leggauss(n_r)
    rs = extent * (x + 1) / 2
    wr = extent / 2 * w * rs * profile(np.minimum(rs, extent))
    out = np.empty(r.size, dtype=complex)
    cos_phi = np.cos((np.arange(n_phi) + 0.5) * np.pi / n_phi)
    for i, (ri, zi) in enumerate(zip(r.ravel(), z.ravel())):
        cp = cos_phi if ri != 0 else np.zeros(1)  # no azimuthal dependence on the axis
        R = np.sqrt(zi**2 + ri**2 + rs[:, None] ** 2 - 2 * ri * rs[:, None] * cp)
        g = np.exp(-1j * k * R) / R
        if baffle == "soft":
            g *= zi * (1j * k + 1 / R) / R
        out[i] = wr @ g.mean(axis=1)
    out = out.reshape(r.shape) * rho * velocity  # (1/2pi) * 2pi from the azimuthal mean
    return out * c if baffle == "soft" else 1j * 2 * np.pi * f0 * out
