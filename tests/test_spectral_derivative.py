"""Spectral derivative of a band-limited sine through the backend (Phase 0, T8).

End-to-end check of the path used by every k-space operator: FFT along one
axis, multiplication by a complex wavenumber array built with ``be.xp``,
inverse FFT. For f = sin(2 pi m x / L) with m < N/2 the spectral derivative is
exact in exact arithmetic, so the tolerance is the dtype tolerance of CLAUDE.md.
No staggering and no k-space correction here (that is Phase 1).
"""

import numpy as np
import pytest

from kspace_mlx.backend import get_backend

TOL = {"numpy": 1e-12, "mlx": 1e-5}


@pytest.mark.parametrize("shape", [(64, 48), (127, 96)], ids=str)
@pytest.mark.parametrize("axis", [0, 1])
def test_spectral_derivative_of_sine(backend_name, shape, axis):
    be = get_backend(backend_name)
    d = (1e-4, 2e-4)  # grid spacings dx, dy [m]
    n = shape[axis]
    L = n * d[axis]
    m = 5
    xi = np.arange(n) * d[axis]
    k0 = 2 * np.pi * m / L
    profile = np.sin(k0 * xi)
    dprofile = k0 * np.cos(k0 * xi)
    other = np.linspace(1.0, 2.0, shape[1 - axis])  # amplitude varies along the other axis
    if axis == 0:
        f, df = np.outer(profile, other), np.outer(dprofile, other)
    else:
        f, df = np.outer(other, profile), np.outer(other, dprofile)

    k = 2 * np.pi * np.fft.fftfreq(n, d=d[axis])
    k_shape = (n, 1) if axis == 0 else (1, n)
    ik = be.asarray(1j * k.reshape(k_shape))

    out = be.ifft(ik * be.fft(be.asarray(f), axis=axis), axis=axis)
    out = be.to_numpy(be.eval(be.xp.real(out)))

    err = np.max(np.abs(out - df)) / np.max(np.abs(df))
    assert err < TOL[backend_name], f"e_rel = {err:.3e}"
