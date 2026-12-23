"""Phase 6b: Rayleigh integral and parametric source fit, on synthetic data (phase-6b.md, T1-T6)."""

import numpy as np
from scipy.special import j1

from examples.sylgard_absorber import rayleigh, source_fit

C, RHO, F0 = 1488.0, 998.0, 1e6
K = 2 * np.pi * F0 / C
A = 14.3e-3


def uniform(a):
    return lambda r: (r <= a).astype(float)


def test_t1_on_axis_uniform_disc():
    z = np.linspace(10e-3, 250e-3, 500)
    p = np.abs(rayleigh.pressure(uniform(A), A, np.zeros_like(z), z, F0, C, RHO, velocity=0.1))
    p_th = 2 * RHO * C * 0.1 * np.abs(np.sin(K * (np.sqrt(z**2 + A**2) - z) / 2))
    assert np.max(np.abs(p - p_th)) / (2 * RHO * C * 0.1) < 1e-4


def test_t2_far_field_directivity():
    R, theta = 5.0, np.radians(np.linspace(0, 20, 81))
    p = np.abs(rayleigh.pressure(uniform(A), A, R * np.sin(theta), R * np.cos(theta), F0, C, RHO))
    x = K * A * np.sin(theta[1:])
    d_th = np.r_[1.0, np.abs(2 * j1(x) / x)]
    assert np.max(np.abs(p / p[0] - d_th)) < 1e-2


def test_t3_profile_and_power():
    a, delta, W = 14e-3, 3e-3, 3.58
    w = source_fit.tapered_disc(a, delta)
    r = np.array([0.0, a - delta / 2, a, a + delta / 2, a + delta])
    np.testing.assert_allclose(w(r), [1, 1, 0.5, 0, 0], atol=1e-12)
    U = source_fit.velocity_for_power(W, a, delta, C, RHO)
    r = (np.arange(200_000) + 0.5) * (a + delta / 2) / 200_000
    power = 0.5 * RHO * C * np.sum((U * w(r)) ** 2 * 2 * np.pi * r) * (r[1] - r[0])
    assert abs(power / W - 1) < 1e-6


def test_t4_beam_centre_and_radial_average():
    x = y = np.arange(-15.5e-3, 15.6e-3, 0.5e-3)
    cx, cy = -0.7e-3, 1.2e-3
    r = np.hypot(x[None, :] - cx, y[:, None] - cy)
    a_map = np.exp(-((r / 6e-3) ** 2)) * (1 + 0.02 * np.random.default_rng(0).standard_normal(r.shape))
    xc, yc = source_fit.beam_centre(x, y, a_map)
    assert np.hypot(xc - cx, yc - cy) < 0.1e-3
    radius, profile = source_fit.radial_average(x, y, a_map, (xc, yc), dr=0.5e-3, r_max=12e-3)
    assert np.max(np.abs(profile - np.exp(-((radius / 6e-3) ** 2)))) < 0.03


def _synthetic(a, delta, gain, shift):
    z = np.arange(15e-3, 220e-3, 0.5e-3)
    W = 3.58
    U = source_fit.velocity_for_power(W, a, delta, C, RHO)
    p = np.abs(rayleigh.pressure(source_fit.tapered_disc(a, delta), a + delta / 2, np.zeros_like(z), z, F0, C, RHO, U))
    noise = 1 + 0.03 * np.random.default_rng(1).standard_normal(z.size)
    return z - shift, gain * p * noise, W  # nominal distance, measured amplitude


def test_t5_fit_with_known_origin():
    z, p, W = _synthetic(13.9e-3, 2.5e-3, 0.9, 0.0)
    fit = source_fit.fit_axial(z, p, W, F0, C, RHO, fit_offset=False)
    assert abs(fit["a"] - 13.9e-3) < 0.1e-3
    assert abs(fit["delta"] - 2.5e-3) < 1e-3
    assert abs(fit["gain"] / 0.9 - 1) < 0.02


def test_t6_fit_with_free_origin():
    z, p, W = _synthetic(13.9e-3, 2.5e-3, 0.9, 2e-3)
    fit = source_fit.fit_axial(z, p, W, F0, C, RHO, fit_offset=True)
    assert abs(fit["a"] - 13.9e-3) < 0.3e-3
    assert abs(fit["offset"] - 2e-3) < 2e-3


def test_fit_accepts_a_start_close_to_a_bound():
    z, p, W = _synthetic(13.9e-3, 2.5e-3, 0.9, 0.0)
    fit = source_fit.fit_axial(z, p, W, F0, C, RHO, fit_offset=False, a0=12.3e-3)
    assert 12e-3 <= fit["a"] <= 16.5e-3
