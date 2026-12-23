"""Parametric axisymmetric source fitted on amplitude measurements (phase 6b).

The source is a baffled disc with a uniform phase and a raised-cosine edge: radius ``a``
(half-amplitude point) and edge width ``delta``. The velocity amplitude comes from the
acoustic power W = (1/2) rho c int (U w)^2 dS (plane-wave relation, radiation-force
balance), never from the hydrophone, whose gain is a free factor of the fit.
Generic code: the measured data are passed as arrays.
"""

import numpy as np
from scipy.optimize import least_squares

from . import rayleigh

N_QUAD = 2000


def tapered_disc(a, delta):
    """Velocity weight w(r): 1 up to a - delta/2, raised cosine to 0 at a + delta/2."""

    def w(r):
        r = np.asarray(r, dtype=float)
        if delta <= 0:
            return (r <= a).astype(float)
        s = np.clip((r - (a - delta / 2)) / delta, 0, 1)
        return 0.5 * (1 + np.cos(np.pi * s))

    return w


def velocity_for_power(W, a, delta, c, rho):
    """Velocity amplitude U [m/s] of the profile (a, delta) radiating the power W [W]."""
    # exact: flat part, then Gauss-Legendre over the cosine edge
    r0 = max(a - delta / 2, 0.0)
    x, wq = np.polynomial.legendre.leggauss(32)
    r = r0 + (a + delta / 2 - r0) * (x + 1) / 2
    area = np.pi * r0**2 + 2 * np.pi * (a + delta / 2 - r0) / 2 * np.sum(wq * tapered_disc(a, delta)(r) ** 2 * r)
    return float(np.sqrt(2 * W / (rho * c * area)))


def source_field(a, delta, W, r, z, f0, c, rho, **quad):
    """Complex pressure of the fitted source at (r, z)."""
    U = velocity_for_power(W, a, delta, c, rho)
    w = tapered_disc(a, delta)
    return rayleigh.pressure(w, a + delta / 2, r, z, f0, c, rho, U, **quad)


def beam_centre(x, y, amplitude, level=0.5):
    """Intensity-weighted centre of the cells above ``level`` times the maximum amplitude.

    ``amplitude`` has shape (len(y), len(x)); NaN cells are ignored.
    """
    X, Y = np.meshgrid(x, y)
    q = np.where(amplitude >= level * np.nanmax(amplitude), amplitude**2, 0.0)
    return float(np.sum(q * X) / q.sum()), float(np.sum(q * Y) / q.sum())


def radial_average(x, y, amplitude, centre, dr, r_max):
    """Azimuthal average in rings of width dr: (mean ring radius, mean amplitude)."""
    X, Y = np.meshgrid(x, y)
    R = np.hypot(X - centre[0], Y - centre[1])
    ok = np.isfinite(amplitude) & (R < r_max)
    ring = (R[ok] / dr).astype(int)
    n = np.bincount(ring)
    keep = n > 0
    return np.bincount(ring, R[ok])[keep] / n[keep], np.bincount(ring, amplitude[ok])[keep] / n[keep]


def window_integral(x, y, intensity):
    """Integral of an intensity map over its window (NaN cells count as zero)."""
    dA = abs(np.median(np.diff(x)) * np.median(np.diff(y)))
    return float(np.nansum(intensity) * dA)


def fit_axial(z, amplitude, W, f0, c, rho, fit_offset=True, a0=14.3e-3, delta0=2e-3):
    """Fit (a, delta, gain[, offset]) on an axial amplitude profile.

    ``z`` is the nominal distance [m]; the true distance is z + offset. ``amplitude`` is in
    pressure units up to the gain (measured = gain * model). Returns a dict with a, delta,
    offset [m], gain, the relative residual and the standard errors (linearised, assuming
    independent residuals).
    """
    z, amplitude = np.asarray(z, dtype=float), np.asarray(amplitude, dtype=float)
    axis = np.zeros_like(z)

    def model(q):
        a, delta = q[0] * 1e-3, q[1] * 1e-3
        offset = q[2] * 1e-3 if fit_offset else 0.0
        return np.abs(source_field(a, delta, W, axis, z + offset, f0, c, rho, n_r=96))

    def residual(q):
        m = model(q)
        gain = m @ amplitude / (m @ m)
        return (gain * m - amplitude) / amplitude.mean()

    lo, hi = [12.0, 0.05], [16.5, 8.0]
    q0 = [a0 * 1e3, delta0 * 1e3]
    if fit_offset:
        lo, hi, q0 = lo + [-6.0], hi + [6.0], q0 + [0.0]
    # several starting points: the axial nulls make the cost function multimodal in (a, offset)
    starts = [[a, *q0[1:]] for a in (q0[0] - 0.6, q0[0], q0[0] + 0.6)]
    best = min((least_squares(residual, np.clip(s, lo, hi), bounds=(lo, hi), x_scale=[0.2, 1.0] + [1.0] * fit_offset,
                              diff_step=1e-6) for s in starts), key=lambda s: s.cost)
    m = model(best.x)
    cov = np.linalg.pinv(best.jac.T @ best.jac) * 2 * best.cost / max(z.size - best.x.size - 1, 1)
    err = np.sqrt(np.diag(cov)) * 1e-3
    return {"a": best.x[0] * 1e-3, "delta": best.x[1] * 1e-3,
            "offset": best.x[2] * 1e-3 if fit_offset else 0.0,
            "gain": float(m @ amplitude / (m @ m)),
            "residual": float(np.sqrt(np.mean(best.fun**2))), "std": dict(zip(("a", "delta", "offset"), err))}
