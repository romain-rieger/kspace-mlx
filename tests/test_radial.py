"""Axisymmetric (WSWA-FFT) radial operators (Phase 4, R1-R3). docs/formulation.md §5.

Treeby, Wise & Cox, JASA 148(4) 2020. Radial grid r_j = j dr (j = 0 ... Ny - 1),
staggered grid r_{j+1/2}; R = Ny dr. WSWA symmetry: p and u_x even about r = 0 and
odd about r = R; u_r odd about 0 and even about R.
"""

import numpy as np
import pytest

from kspace_mlx.backend import get_backend
from kspace_mlx.grid import KGrid
from kspace_mlx.radial import RadialOperators, mirror

TOL = {"numpy": 1e-12, "mlx": 1e-5}  # CLAUDE.md, spectral unit tests


def _to_np(a):
    return np.asarray(a, dtype=float)


def test_mirror_symmetries():
    """R3: the expanded fields (4 Ny points along r) have the WSWA symmetries."""
    be = get_backend("numpy")
    Nx, Ny = 3, 7
    f = np.random.default_rng(0).standard_normal((Nx, Ny))
    M = 4 * Ny
    m = np.arange(M)
    # nodes r_m = m dr: p even about 0 (period 4R), odd about R (index Ny)
    e = _to_np(mirror(be, f, "p"))
    assert e.shape == (Nx, M)
    assert np.array_equal(e[:, :Ny], f)
    assert np.array_equal(e[:, (-m) % M], e)
    assert np.array_equal(e[:, (2 * Ny - m) % M], -e)
    # staggered points r_{m+1/2}: mirror about 0 maps m -> -1 - m, about R maps m -> 2 Ny - 1 - m
    for kind, s0, sR in (("ur", -1, +1), ("ur_over_r", +1, -1)):
        e = _to_np(mirror(be, f, kind))
        assert np.array_equal(e[:, :Ny], f)
        assert np.array_equal(e[:, (-1 - m) % M], s0 * e)
        assert np.array_equal(e[:, (2 * Ny - 1 - m) % M], sR * e)


@pytest.mark.parametrize("Nx, Ny, n, q", [(64, 32, 4, 2), (48, 40, 3, 3)])
def test_gradient_of_a_band_limited_field(backend_name, Nx, Ny, n, q):
    """R1: kappa = 1 (c_ref = 0); p = cos(k_q r) cos(k_x x), k_q = (2q+1) pi / (2R), is
    represented exactly on the mirrored grid: dp/dr at r + dr/2, dp/dx at x + dx/2,
    and du_x/dx at x - dx/2 for u_x = p, are exact."""
    be = get_backend(backend_name)
    dx, dr = 1e-4, 8e-5
    grid = KGrid(Nx, dx, Ny, dr)
    ops = RadialOperators(be, grid, c_ref=0.0, dt=1e-8)
    x = (np.arange(Nx) * dx)[:, None]
    r = (np.arange(Ny) * dr)[None, :]
    kx, kq = 2 * np.pi * n / (Nx * dx), (2 * q + 1) * np.pi / (2 * Ny * dr)
    p = np.cos(kq * r) * np.cos(kx * x)
    dpdx, dpdr = (_to_np(a) for a in ops.grad_p(be.asarray(p)))
    ref_dr = -kq * np.sin(kq * (r + dr / 2)) * np.cos(kx * x)
    ref_dx = -kx * np.cos(kq * r) * np.sin(kx * (x + dx / 2))
    assert np.max(np.abs(dpdr - ref_dr)) / kq < TOL[backend_name]
    assert np.max(np.abs(dpdx - ref_dx)) / kx < TOL[backend_name]
    duxdx, _ = (_to_np(a) for a in ops.div_u(be.asarray(p), be.asarray(np.zeros_like(p))))
    ref = -kx * np.cos(kq * r) * np.sin(kx * (x - dx / 2))
    assert np.max(np.abs(duxdx - ref)) / kx < TOL[backend_name]


def _modal_operators(Nx, Ny, dx, dr, c_ref, dt):
    """Independent evaluation of the WSWA operators by a modal expansion.

    Along r the mirrored fields contain only the odd harmonics k_q = (2q+1) pi / (2R),
    q = 0 ... Ny - 1: p = sum a_q cos(k_q r) on the nodes, u_r = sum b_q sin(k_q r) and
    u_r / r = sum c_q cos(k_q r) on the staggered points. Coefficients from a linear
    solve; along x a periodic FFT; kappa = sinc(c_ref |k| dt / 2), |k|^2 = k_x^2 + k_q^2.
    """
    R = Ny * dr
    kq = (2 * np.arange(Ny) + 1) * np.pi / (2 * R)
    r = np.arange(Ny) * dr
    rs = r + dr / 2
    kx = 2 * np.pi * np.fft.fftfreq(Nx, dx)
    kap = np.sinc(c_ref * np.sqrt(kx[:, None] ** 2 + kq[None, :] ** 2) * dt / 2 / np.pi)
    C_node, C_sg, S_sg = np.cos(np.outer(r, kq)), np.cos(np.outer(rs, kq)), np.sin(np.outer(rs, kq))
    sx_pos = 1j * kx * np.exp(1j * kx * dx / 2)
    sx_neg = 1j * kx * np.exp(-1j * kx * dx / 2)

    def radial_coeffs(f, basis):  # f: (Nx, Ny) after FFT along x
        return np.linalg.solve(basis, f.T).T

    def grad_p(p):
        a = radial_coeffs(np.fft.fft(p, axis=0), C_node) * kap
        dpdx = np.real(np.fft.ifft((sx_pos[:, None] * a) @ C_node.T, axis=0))
        dpdr = np.real(np.fft.ifft((a * -kq) @ S_sg.T, axis=0))
        return dpdx, dpdr

    def div_u(ux, ur):
        a = radial_coeffs(np.fft.fft(ux, axis=0), C_node) * kap
        duxdx = np.real(np.fft.ifft((sx_neg[:, None] * a) @ C_node.T, axis=0))
        b = radial_coeffs(np.fft.fft(ur, axis=0), S_sg) * kap
        c = radial_coeffs(np.fft.fft(ur / rs[None, :], axis=0), C_sg) * kap
        dur = np.real(np.fft.ifft((b * kq + c) @ C_node.T, axis=0))
        return duxdx, dur

    return grad_p, div_u


@pytest.mark.parametrize("Nx, Ny", [(32, 24), (27, 31)])
def test_wswa_fft_matches_modal_expansion(Nx, Ny):
    """R2: gradient and divergence (with the u_r/r term and kappa) on the mirrored FFT grid
    equal an independent modal (cosine / sine series) evaluation, for random fields."""
    be = get_backend("numpy")
    dx, dr, c_ref, dt = 1e-4, 8e-5, 1500.0, 2e-8
    grid = KGrid(Nx, dx, Ny, dr)
    ops = RadialOperators(be, grid, c_ref=c_ref, dt=dt)
    grad_ref, div_ref = _modal_operators(Nx, Ny, dx, dr, c_ref, dt)
    rng = np.random.default_rng(1)
    p, ux, ur = (rng.standard_normal((Nx, Ny)) for _ in range(3))
    for got, ref in zip(ops.grad_p(p), grad_ref(p)):
        assert np.max(np.abs(got - ref)) / np.max(np.abs(ref)) < 1e-12
    for got, ref in zip(ops.div_u(ux, ur), div_ref(ux, ur)):
        assert np.max(np.abs(got - ref)) / np.max(np.abs(ref)) < 1e-12
