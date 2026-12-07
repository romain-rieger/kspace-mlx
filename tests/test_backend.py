"""Unit tests for the backend layer (Phase 0, tests T1-T3)."""

import numpy as np
import pytest

from kspace_mlx.backend import get_backend

# Tolerances of CLAUDE.md ("TDD cycle") for operations exact in exact arithmetic.
TOL = {"numpy": 1e-12, "mlx": 1e-5}


def rel_err(a, ref):
    return np.max(np.abs(a - ref)) / np.max(np.abs(ref))


# T1 -------------------------------------------------------------------------
def test_get_backend_returns_named_backend(backend_name):
    be = get_backend(backend_name)
    assert be.name == backend_name


def test_get_backend_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend("cupy")


# T2 -------------------------------------------------------------------------
def test_dtype_policy(backend_name):
    be = get_backend(backend_name)
    if backend_name == "numpy":
        assert be.real_dtype == np.float64
        assert be.complex_dtype == np.complex128
    else:
        import mlx.core as mx

        assert be.real_dtype == mx.float32
        assert be.complex_dtype == mx.complex64


# T3 -------------------------------------------------------------------------
def test_asarray_round_trip_real(backend_name):
    be = get_backend(backend_name)
    rng = np.random.default_rng(0)
    a = rng.standard_normal((17, 23))
    b = be.to_numpy(be.eval(be.asarray(a)))
    assert isinstance(b, np.ndarray)
    assert b.shape == a.shape
    assert b.dtype == (np.float64 if backend_name == "numpy" else np.float32)
    # Exact for float64; float32 rounding is at most 2**-24 relative per entry.
    assert rel_err(b, a) <= (0.0 if backend_name == "numpy" else 2.0**-24)


def test_asarray_round_trip_complex(backend_name):
    be = get_backend(backend_name)
    rng = np.random.default_rng(1)
    a = rng.standard_normal((8, 5)) + 1j * rng.standard_normal((8, 5))
    b = be.to_numpy(be.eval(be.asarray(a)))
    assert b.dtype == (np.complex128 if backend_name == "numpy" else np.complex64)
    assert rel_err(b, a) <= (0.0 if backend_name == "numpy" else 2.0**-24 * np.sqrt(2))


def test_eval_returns_its_arguments(backend_name):
    be = get_backend(backend_name)
    x = be.asarray(np.arange(4.0))
    y = be.asarray(np.ones(3))
    x2, y2 = be.eval(x * 2, y + 1)
    np.testing.assert_array_equal(be.to_numpy(x2), [0.0, 2.0, 4.0, 6.0])
    np.testing.assert_array_equal(be.to_numpy(y2), [2.0, 2.0, 2.0])


# T3b ------------------------------------------------------------------------
# Review finding: masks (bool) and index arrays (int) must keep their dtype,
# and an array already on the backend must not round-trip through the host.
def test_asarray_preserves_bool_and_int(backend_name):
    be = get_backend(backend_name)
    mask = be.asarray(np.array([[True, False], [False, True]]))
    idx = be.asarray(np.array([3, 1, 2], dtype=np.int32))
    assert be.to_numpy(mask).dtype == np.bool_
    assert be.to_numpy(idx).dtype == np.int32
    np.testing.assert_array_equal(be.to_numpy(mask), [[True, False], [False, True]])


def test_asarray_keeps_backend_array_with_policy_dtype(backend_name):
    be = get_backend(backend_name)
    a = be.asarray(np.arange(6.0).reshape(2, 3))
    assert be.asarray(a) is a
