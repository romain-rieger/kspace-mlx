"""k-space operators (Phase 1, T4-T6). docs/formulation.md §2."""

import numpy as np
import pytest

from kspace_mlx.backend import get_backend
from kspace_mlx.grid import KGrid
from kspace_mlx.operators import kappa, shift_derivative

TOL = {"numpy": 1e-12, "mlx": 1e-5}


@pytest.mark.parametrize("shape", [(128, 128), (121, 100)], ids=str)
def test_kappa(shape):
    """T4: kappa = sinc(c_ref |k| dt / 2) in FFT order, kappa(0) = 1."""
    kgrid = KGrid(shape[0], 1e-4, shape[1], 8e-5)
    c_ref, dt = 1500.0, 2e-8
    kap = kappa(kgrid, c_ref, dt)
    k_fft = np.sqrt(
        (2 * np.pi * np.fft.fftfreq(shape[0], 1e-4))[:, None] ** 2
        + (2 * np.pi * np.fft.fftfreq(shape[1], 8e-5))[None, :] ** 2
    )
    ref = np.sinc(c_ref * k_fft * dt / 2 / np.pi)  # numpy sinc is sin(pi x)/(pi x)
    assert kap.shape == shape and kap.dtype == np.float64
    assert kap[0, 0] == 1.0
    assert np.max(np.abs(kap - ref)) < 1e-15


@pytest.mark.parametrize("n, m", [(64, 4), (127, 5), (256, 8)])
@pytest.mark.parametrize("sign", [+1, -1])
@pytest.mark.parametrize("axis", [0, 1])
def test_staggered_derivative_of_sine(backend_name, n, m, sign, axis):
    """T5: F^-1{i k exp(+-i k d/2) F f} = f'(x +- d/2) for a band-limited sine."""
    be = get_backend(backend_name)
    d = 1e-4 if axis == 0 else 8e-5
    L = n * d
    x = np.arange(n) * d
    k0 = 2 * np.pi * m / L
    f = np.sin(k0 * x)
    df = k0 * np.cos(k0 * (x + sign * d / 2))
    other = np.linspace(1.0, 2.0, 7)
    if axis == 0:
        f2, df2 = np.outer(f, other), np.outer(df, other)
        kvec = KGrid(n, d, 7, 1e-4).kx_vec
    else:
        f2, df2 = np.outer(other, f), np.outer(other, df)
        kvec = KGrid(7, 1e-4, n, d).ky_vec
    op = shift_derivative(kvec, d, sign)
    op = op.reshape((n, 1) if axis == 0 else (1, n))
    out = be.ifft(be.asarray(op) * be.fft(be.asarray(f2), axis=axis), axis=axis)
    out = be.to_numpy(be.eval(be.xp.real(out)))
    err = np.max(np.abs(out - df2)) / np.max(np.abs(df2))
    assert err < TOL[backend_name], f"e_rel = {err:.3e}"


@pytest.mark.parametrize("n", [64, 65])
@pytest.mark.parametrize("sign", [+1, -1])
def test_shift_derivative_is_ifftshift_of_kwave_expression(n, sign):
    """T6: FFT-order multiplier = ifftshift(1i kx_vec exp(+-1i kx_vec dx/2)); Nyquist term real."""
    dx = 1e-4
    kvec = KGrid(n, dx, 4, dx).kx_vec
    op = shift_derivative(kvec, dx, sign)
    ref = np.fft.ifftshift(1j * kvec * np.exp(sign * 1j * kvec * dx / 2))
    np.testing.assert_array_equal(op, ref)
    # Same wavenumbers as numpy's FFT order, up to 1 ulp: k-Wave computes
    # (2 pi/dx)(n/N), numpy 2 pi n/(N dx). Tolerance approved by Romain (2026-12-08).
    np.testing.assert_allclose(
        np.fft.ifftshift(kvec), 2 * np.pi * np.fft.fftfreq(n, dx), rtol=1e-15, atol=0
    )
    if n % 2 == 0:
        nyq = op[n // 2]
        assert abs(nyq.imag) < 1e-12 * abs(nyq.real)
