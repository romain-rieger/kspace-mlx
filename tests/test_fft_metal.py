"""Accurate GPU FFT (Metal kernel) vs numpy.fft in float64 (Phase 2, F3, tests M1-M3).

Metric: e_2 = ||a - ref||_2 / ||ref||_2, ref = numpy.fft in complex128 applied
to the same complex64 data. Tolerance 3e-7 (phase-2.md, to be confirmed by
Romain): a float32 FFT has an error of a few eps * log(N); mx.fft on the GPU
reaches 3-5e-7 (phase-2.md, F1 diagnosis).
"""

import warnings

import numpy as np
import pytest

pytestmark = pytest.mark.gpu
mx = pytest.importorskip("mlx.core")
from kspace_mlx import fft_metal  # noqa: E402

TOL_E2 = 3e-7
SIZES = [1, 2, 8, 64, 141, 199, 250, 2000, 2048, 4096]


def e2(a, ref):
    return np.linalg.norm(a - ref) / np.linalg.norm(ref)


def data(shape, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("inverse", [False, True])
def test_fft_1d_matches_float64(n, axis, inverse):
    """M1: one 1D transform along axis 0 or 1, forward or inverse (backward normalisation)."""
    shape = (n, 12) if axis == 0 else (12, n)
    z = data(shape, seed=n)
    ref = (np.fft.ifft if inverse else np.fft.fft)(z.astype(np.complex128), axis=axis)
    out = np.array(fft_metal.fft(mx.array(z), axis=axis, inverse=inverse))
    assert out.dtype == np.complex64 and out.shape == shape
    if n == 1:
        np.testing.assert_array_equal(out, z)
    else:
        assert e2(out, ref) < TOL_E2, f"e_2 = {e2(out, ref):.3e}"


def test_real_input_and_fftn():
    """M1: real float32 input is accepted; fftn / ifftn over (0, 1) round trip."""
    z = np.random.default_rng(1).standard_normal((96, 80)).astype(np.float32)
    ref = np.fft.fftn(z.astype(np.float64))
    out = np.array(fft_metal.fftn(mx.array(z), axes=(0, 1)))
    assert e2(out, ref) < TOL_E2, f"e_2 = {e2(out, ref):.3e}"
    back = np.array(fft_metal.fftn(mx.array(out), axes=(0, 1), inverse=True))
    assert e2(back, z) < TOL_E2, f"round trip e_2 = {e2(back, z):.3e}"


@pytest.mark.parametrize("shape", [(2048, 1024), (2040, 290)])
def test_more_accurate_than_mx_fft(shape):
    """M2: on the target sizes, the Metal FFT error is less than half that of mx.fft."""
    z = np.random.default_rng(2).standard_normal(shape).astype(np.float32)
    ref = np.fft.fft2(z.astype(np.float64))
    ours = e2(np.array(fft_metal.fftn(mx.array(z), axes=(0, 1))), ref)
    theirs = e2(np.array(mx.fft.fft2(mx.array(z))), ref)
    assert ours < theirs / 2, f"metal {ours:.2e}, mx.fft {theirs:.2e}"


def test_large_size_falls_back_with_warning():
    """M3: N > MAX_N (threadgroup memory) uses mx.fft and warns."""
    n = fft_metal.MAX_N * 2
    z = data((n, 2))
    with pytest.warns(RuntimeWarning, match="mx.fft"):
        out = np.array(fft_metal.fft(mx.array(z), axis=0))
    assert e2(out, np.fft.fft(z.astype(np.complex128), axis=0)) < 1e-5


def test_mlx_backend_uses_the_metal_fft():
    """M4: the mlx backend's fft/ifft/fftn/ifftn are the Metal kernel; fft_impl='mlx' keeps mx.fft."""
    from kspace_mlx.backend import MlxBackend, get_backend

    be = get_backend("mlx")
    z = mx.array(data((64, 48)))
    for got, ref in (
        (be.fftn(z, (0, 1)), fft_metal.fftn(z, (0, 1))),
        (be.ifftn(z, (0, 1)), fft_metal.fftn(z, (0, 1), inverse=True)),
        (be.fft(z, axis=0), fft_metal.fft(z, 0)),
        (be.ifft(z, axis=1), fft_metal.fft(z, 1, inverse=True)),
    ):
        np.testing.assert_array_equal(np.array(got), np.array(ref))
    plain = MlxBackend(fft_impl="mlx")
    np.testing.assert_array_equal(np.array(plain.fftn(z, (0, 1))), np.array(mx.fft.fftn(z, axes=(0, 1))))
    with pytest.raises(ValueError, match="fft_impl"):
        MlxBackend(fft_impl="fftw")


@pytest.mark.parametrize("n", [509, 1031, 2039, 2062])
@pytest.mark.parametrize("inverse", [False, True])
def test_large_prime_factors(n, inverse):
    """M5: sizes with a prime factor > 13 (Bluestein) keep e_2 < 3e-7 (mx.fft: 4.2-4.8e-7)."""
    z = data((16, n), seed=n)
    ref = (np.fft.ifft if inverse else np.fft.fft)(z.astype(np.complex128), axis=1)
    out = np.array(fft_metal.fft(mx.array(z), axis=1, inverse=inverse))
    assert e2(out, ref) < TOL_E2, f"e_2 = {e2(out, ref):.3e}"


def test_large_prime_beyond_bluestein_falls_back_with_warning():
    """M6: a prime factor > 13 with 2N - 1 > MAX_N (N = 4093, prime) uses mx.fft and warns."""
    z = data((4093, 2))
    with pytest.warns(RuntimeWarning, match="mx.fft"):
        out = np.array(fft_metal.fft(mx.array(z), axis=0))
    assert e2(out, np.fft.fft(z.astype(np.complex128), axis=0)) < 1e-5
