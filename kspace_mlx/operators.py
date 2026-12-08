"""k-space operators of the first-order pseudospectral scheme.

``docs/formulation.md`` §2; Tabei, Mast & Waag, JASA 111(1) 2002;
Treeby & Cox, J. Biomed. Opt. 15(2) 2010.

All operators are returned in FFT order (``numpy.fft.fftfreq`` order, i.e.
``ifftshift`` of the k-Wave order of :class:`~kspace_mlx.grid.KGrid`), as
float64 / complex128 numpy arrays built once on the host. The solver casts
them to the backend dtype (k-Wave also builds them in double before
``DataCast``).
"""

import numpy as np


def kappa(kgrid, c_ref, dt):
    """k-space correction ``kappa = sinc(c_ref |k| dt / 2)``, ``sinc(x) = sin(x)/x``.

    Shape ``(Nx, Ny)``, FFT order. For a homogeneous medium with ``c0 = c_ref``
    it makes the second-order time stepping exact in the linear case.
    """
    x = c_ref * np.fft.ifftshift(kgrid.k) * dt / 2
    return np.sinc(x / np.pi)  # numpy.sinc(t) = sin(pi t) / (pi t), with value 1 at t = 0


def shift_derivative(k_vec, d, sign):
    """Spectral derivative with a half-cell shift, ``i k exp(sign i k d / 2)``.

    ``k_vec`` is a wavenumber vector in k-Wave order (``kgrid.kx_vec`` or
    ``kgrid.ky_vec``), ``d`` the grid spacing along that axis, ``sign = +1``
    (derivative evaluated at ``x + d/2``: pressure gradient onto the staggered
    velocity grid) or ``-1`` (at ``x - d/2``: velocity divergence back onto the
    regular grid). Returns a 1D complex array in FFT order.

    For even ``N`` the Nyquist wavenumber ``-pi/d`` gives a real multiplier
    (``i (-pi/d) exp(-+ i pi/2) = -+ pi/d``), so a real field keeps a Hermitian
    spectrum and the real part of the inverse FFT loses nothing.
    """
    if sign not in (1, -1):
        raise ValueError("sign must be +1 or -1")
    k_vec = np.asarray(k_vec, dtype=float)
    return np.fft.ifftshift(1j * k_vec * np.exp(sign * 1j * k_vec * d / 2))


def shift_half_cell(k_vec, d, sign):
    """Half-cell spectral shift ``exp(sign i k d / 2)`` in FFT order (1D).

    ``sign = -1`` moves a field from the staggered grid (``x + d/2``) back to
    the regular grid: ``F^-1{exp(-i k d/2) F f}(x) = f(x - d/2)`` for a
    band-limited ``f``. Used for ``u_non_staggered`` (k-Wave's
    ``record.x_shift_neg``).
    """
    if sign not in (1, -1):
        raise ValueError("sign must be +1 or -1")
    k_vec = np.asarray(k_vec, dtype=float)
    return np.fft.ifftshift(np.exp(sign * 1j * k_vec * d / 2))
