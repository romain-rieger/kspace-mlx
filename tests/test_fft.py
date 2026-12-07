"""FFT wrappers of the backend layer vs numpy.fft (Phase 0, tests T4-T7, T9).

Reference: numpy.fft in float64 / complex128 applied to the original (float64)
data. Metric: e_rel = max|a - a_ref| / max|a_ref|.
"""

import numpy as np
import pytest

from kspace_mlx.backend import get_backend

TOL = {"numpy": 1e-12, "mlx": 1e-5}

# Even, mixed-radix, non-smooth and prime sizes.
SHAPES = [(64, 64), (96, 80), (100, 54), (127, 131), (256, 250)]
AXES_1D = [0, 1]
AXES_ND = [(0, 1), (0,), (1,)]


def rel_err(a, ref):
    return np.max(np.abs(a - ref)) / np.max(np.abs(ref))


def random_real(shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def random_complex(shape, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def check(be, out, ref):
    out = be.to_numpy(be.eval(out))
    assert out.shape == ref.shape
    assert np.iscomplexobj(out) == np.iscomplexobj(ref)
    err = rel_err(out, ref)
    assert err < TOL[be.name], f"e_rel = {err:.3e}"
    return err


# T4 -------------------------------------------------------------------------
@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("axis", AXES_1D)
def test_fft_ifft(backend_name, shape, axis):
    be = get_backend(backend_name)
    a = random_complex(shape)
    check(be, be.fft(be.asarray(a), axis=axis), np.fft.fft(a, axis=axis))
    check(be, be.ifft(be.asarray(a), axis=axis), np.fft.ifft(a, axis=axis))


# T5 -------------------------------------------------------------------------
@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("axes", AXES_ND, ids=str)
def test_fftn_ifftn(backend_name, shape, axes):
    be = get_backend(backend_name)
    a = random_complex(shape)
    check(be, be.fftn(be.asarray(a), axes=axes), np.fft.fftn(a, axes=axes))
    check(be, be.ifftn(be.asarray(a), axes=axes), np.fft.ifftn(a, axes=axes))


# T6 -------------------------------------------------------------------------
@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("axis", AXES_1D)
def test_rfft_irfft(backend_name, shape, axis):
    be = get_backend(backend_name)
    x = random_real(shape)
    n = shape[axis]
    X = np.fft.rfft(x, axis=axis)
    check(be, be.rfft(be.asarray(x), axis=axis), X)
    check(be, be.irfft(be.asarray(X), n=n, axis=axis), np.fft.irfft(X, n=n, axis=axis))


# T7 -------------------------------------------------------------------------
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_rfftn_irfftn(backend_name, shape):
    be = get_backend(backend_name)
    x = random_real(shape)
    X = np.fft.rfftn(x, axes=(0, 1))
    check(be, be.rfftn(be.asarray(x), axes=(0, 1)), X)
    check(
        be,
        be.irfftn(be.asarray(X), s=shape, axes=(0, 1)),
        np.fft.irfftn(X, s=shape, axes=(0, 1)),
    )


# T9 -------------------------------------------------------------------------
@pytest.mark.gpu
def test_mlx_fft_runs_on_gpu():
    mx = pytest.importorskip("mlx.core")
    assert mx.default_device() == mx.gpu
    a = random_complex((127, 131))
    out = mx.fft.fftn(mx.array(a.astype(np.complex64)), axes=(0, 1), stream=mx.gpu)
    mx.eval(out)
    err = rel_err(np.array(out), np.fft.fftn(a))
    assert err < TOL["mlx"], f"e_rel = {err:.3e}"
