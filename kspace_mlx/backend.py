"""Backend layer: one algorithm, two array libraries.

* ``numpy``: float64 / complex128 on the CPU. Reference for numerical correctness.
* ``mlx``: float32 / complex64 on the Apple Silicon GPU (MLX has no float64 on
  the GPU). Used for performance.

Solver code receives a :class:`Backend` and only uses its attributes:

* ``xp``: the array namespace (``numpy`` or ``mlx.core``) for element-wise math;
* ``real_dtype`` / ``complex_dtype``: the dtype policy;
* ``asarray`` / ``to_numpy``: host <-> device conversion, outside the time loop only;
* ``eval``: forces evaluation of MLX's lazy graph (no-op for numpy);
* FFT wrappers with explicit axes (array axis 0 = x, axis 1 = y, as in k-Wave).

Any difference between the two backends must be explainable by precision alone
(CLAUDE.md, ground rule 3).
"""

import numpy as np

_NAMES = ("numpy", "mlx")


class Backend:
    """Common interface. Subclasses set ``name``, ``xp`` and the dtype policy."""

    name = None
    xp = None
    real_dtype = None
    complex_dtype = None

    def __repr__(self):
        return f"<Backend {self.name}: {self.real_dtype}, {self.complex_dtype}>"

    # FFT wrappers. Axes are always explicit: solver code never relies on a
    # default axis. Normalisation is numpy's "backward" convention (1/N on the
    # inverse). No fftshift: frequencies follow numpy.fft.fftfreq ordering.
    # numpy.fft and mlx.core.fft share these signatures (checked by
    # tests/test_fft.py against numpy.fft in float64).

    def fft(self, a, axis):
        return self.xp.fft.fft(a, axis=axis)

    def ifft(self, a, axis):
        return self.xp.fft.ifft(a, axis=axis)

    def fftn(self, a, axes):
        return self.xp.fft.fftn(a, axes=tuple(axes))

    def ifftn(self, a, axes):
        return self.xp.fft.ifftn(a, axes=tuple(axes))

    def rfft(self, a, axis):
        return self.xp.fft.rfft(a, axis=axis)

    def irfft(self, a, n, axis):
        """Inverse of :meth:`rfft`. ``n`` (output length along ``axis``) is required."""
        return self.xp.fft.irfft(a, n=n, axis=axis)

    def rfftn(self, a, axes):
        return self.xp.fft.rfftn(a, axes=tuple(axes))

    def irfftn(self, a, s, axes):
        """Inverse of :meth:`rfftn`. ``s`` (output shape along ``axes``) is required."""
        return self.xp.fft.irfftn(a, s=tuple(s), axes=tuple(axes))


class NumpyBackend(Backend):
    """float64 / complex128 reference backend."""

    name = "numpy"
    xp = np
    real_dtype = np.float64
    complex_dtype = np.complex128

    def asarray(self, a):
        """Convert ``a`` to an ndarray.

        Floating-point data (physical fields) is cast to the policy dtype,
        real or complex. Boolean and integer data (masks, indices) keep their
        dtype. An ndarray that already has the right dtype is returned as is.
        """
        a = np.asarray(a)
        dtype = _target_dtype(a.dtype, self.real_dtype, self.complex_dtype)
        return np.asarray(a, dtype=dtype)

    def to_numpy(self, a):
        return np.asarray(a)

    def compile(self, fn):
        """No-op (numpy is eager): returns ``fn``."""
        return fn

    def eval(self, *arrays):
        """No-op (numpy is eager). Returns its argument(s) unchanged."""
        return arrays[0] if len(arrays) == 1 else arrays


class MlxBackend(Backend):
    """float32 / complex64 GPU backend (Apple MLX)."""

    name = "mlx"

    def __init__(self, fft_impl="metal"):
        """``fft_impl``: ``"metal"`` (default, :mod:`kspace_mlx.fft_metal`, accurate
        twiddles) or ``"mlx"`` (``mx.fft``, kept for benchmarks and comparison)."""
        import mlx.core as mx

        if fft_impl not in ("metal", "mlx"):
            raise ValueError(f"fft_impl must be 'metal' or 'mlx', got {fft_impl!r}")
        self.xp = mx
        self.real_dtype = mx.float32
        self.complex_dtype = mx.complex64
        self.fft_impl = fft_impl

    # Complex FFTs: Metal kernel by default (docs/progress/phase-2.md, F3).
    # rfft / irfft / rfftn / irfftn keep mx.fft (not used by the solvers).

    def fft(self, a, axis):
        if self.fft_impl == "mlx":
            return super().fft(a, axis)
        from . import fft_metal

        return fft_metal.fft(a, axis)

    def ifft(self, a, axis):
        if self.fft_impl == "mlx":
            return super().ifft(a, axis)
        from . import fft_metal

        return fft_metal.fft(a, axis, inverse=True)

    def fftn(self, a, axes):
        if self.fft_impl == "mlx":
            return super().fftn(a, axes)
        from . import fft_metal

        return fft_metal.fftn(a, axes)

    def ifftn(self, a, axes):
        if self.fft_impl == "mlx":
            return super().ifftn(a, axes)
        from . import fft_metal

        return fft_metal.fftn(a, axes, inverse=True)

    def asarray(self, a):
        """Copy ``a`` to an MLX array.

        Floating-point data (physical fields) is cast to float32 / complex64;
        the cast is done by numpy on the host, so that float64 data never
        reaches the GPU (unsupported there). Boolean and integer data (masks,
        indices) keep their dtype. An MLX array is not copied through the
        host: it is returned as is, or cast on the device if its dtype differs.
        """
        mx = self.xp
        if isinstance(a, mx.array):
            if a.dtype in (mx.float16, mx.bfloat16, mx.float64):
                return a.astype(mx.float32)
            return a  # float32, complex64, bool and integer dtypes are kept
        a = np.asarray(a)
        dtype = _target_dtype(a.dtype, np.float32, np.complex64)
        return mx.array(np.asarray(a, dtype=dtype))

    def to_numpy(self, a):
        return np.array(a)

    def compile(self, fn):
        """``mx.compile(fn)``: the graph of ``fn`` is traced once per input shape and
        dtype and its element-wise operations are fused into fewer GPU kernels.
        Arrays captured by ``fn`` (operators, medium, PML) are constants of the graph."""
        return self.xp.compile(fn)

    def eval(self, *arrays):
        """Evaluate the lazy graph of the given arrays. Returns its argument(s)."""
        self.xp.eval(*arrays)
        return arrays[0] if len(arrays) == 1 else arrays


def _target_dtype(dtype, real_dtype, complex_dtype):
    """Dtype policy for host data: floats -> real, complex -> complex, others kept."""
    if np.issubdtype(dtype, np.complexfloating):
        return complex_dtype
    if np.issubdtype(dtype, np.floating):
        return real_dtype
    return dtype


def get_backend(name):
    """Return the backend called ``name`` (``"numpy"`` or ``"mlx"``)."""
    if name == "numpy":
        return NumpyBackend()
    if name == "mlx":
        return MlxBackend()
    raise ValueError(f"unknown backend {name!r}; expected one of {_NAMES}")
