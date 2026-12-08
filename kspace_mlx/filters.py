"""Spatial smoothing in k-space, equivalent to k-Wave's ``smooth``.

``docs/formulation.md`` §4. k-Wave smooths the initial pressure ``p0`` by
default (``Smooth`` option) to reduce the Gibbs oscillations of a
discontinuous distribution (Treeby & Cox, J. Biomed. Opt. 15(2) 2010).

The spectrum of the field is multiplied by a 2D Blackman window (alpha =
0.16) built by rotation of a 1D window:

* along each axis the window is symmetric for an odd size ``N`` and periodic
  for an even size (built on ``N + 1`` points, last point dropped), so that
  its maximum falls on the DC component of the ``fftshift``-ed spectrum;
* the 1D window of length ``L = max(N')`` (``N'`` = the sizes after the
  ``+1``) is sampled on ``[-(L-1)/2, (L-1)/2]``; the 2D window is its linear
  interpolation at radius ``r = sqrt(x^2 + y^2)``, with ``r`` clipped to
  ``(L-1)/2``.

Done once on the host in float64.
"""

import numpy as np

BLACKMAN_ALPHA = 0.16


def blackman(L, alpha=BLACKMAN_ALPHA):
    """Symmetric Blackman window of length ``L``."""
    n = np.arange(L)
    a0, a1, a2 = (1 - alpha) / 2, 0.5, alpha / 2
    return a0 - a1 * np.cos(2 * np.pi * n / (L - 1)) + a2 * np.cos(4 * np.pi * n / (L - 1))


def blackman_window_2d(shape):
    """Rotated 2D Blackman window in ``fftshift`` order, shape ``shape``."""
    sizes = [n + (1 - n % 2) for n in shape]  # even sizes: periodic window
    L = max(sizes)
    radius = (L - 1) / 2
    win_lin = blackman(L)
    axis_ref = np.linspace(-radius, radius, L)
    x = np.linspace(-radius, radius, sizes[0])[:, None]
    y = np.linspace(-radius, radius, sizes[1])[None, :]
    r = np.minimum(np.sqrt(x**2 + y**2), radius)
    win = np.interp(r, axis_ref, win_lin)
    return np.abs(win[: shape[0], : shape[1]])


def smooth(mat, restore_max=False):
    """Smooth a 2D array with the rotated Blackman window applied in k-space.

    With ``restore_max=True`` the result is rescaled so that its maximum
    magnitude equals that of the input (as k-Wave does for ``p0``).
    """
    mat = np.asarray(mat, dtype=float)
    if mat.ndim != 2:
        raise ValueError("smooth expects a 2D array")
    win = np.fft.ifftshift(blackman_window_2d(mat.shape))
    out = np.real(np.fft.ifftn(np.fft.fftn(mat) * win))
    if restore_max:
        out *= np.max(np.abs(mat)) / np.max(np.abs(out))
    return out
