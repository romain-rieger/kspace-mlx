"""Computational grid, equivalent to k-Wave's ``kWaveGrid`` (2D).

Treeby & Cox, J. Biomed. Opt. 15(2) 2010; k-Wave User Manual (``kWaveGrid``).

Conventions (k-Wave; ``docs/formulation.md`` §2):

* array axis 0 = x, axis 1 = y;
* wavenumber vectors in k-Wave order, i.e. ``fftshift``-ed, with the DC
  component at index ``N // 2``: ``kx_vec = (2 pi / dx) n / Nx`` with
  ``n = -Nx/2 ... Nx/2 - 1`` (even ``Nx``) or ``-(Nx-1)/2 ... (Nx-1)/2`` (odd
  ``Nx``). For even ``Nx`` the Nyquist wavenumber ``-pi/dx`` is included once,
  with a negative sign;
* positions ``x_vec = dx n``: the grid is centred on x = 0 (index ``Nx // 2``);
* ``ifftshift(kx_vec)`` equals ``2 pi numpy.fft.fftfreq(Nx, dx)`` for both
  parities. Operators use that FFT order (see :mod:`kspace_mlx.operators`).

All quantities are float64 numpy arrays, computed once on the host.
"""

import numpy as np

CFL_DEFAULT = 0.3  # k-Wave default for k-space simulations


class KGrid:
    """2D Cartesian grid ``KGrid(Nx, dx, Ny, dy)`` (same argument order as ``kWaveGrid``).

    Time stepping is undefined until :meth:`make_time` or :meth:`set_time` is called.
    """

    def __init__(self, Nx, dx, Ny, dy):
        self.Nx, self.Ny = int(Nx), int(Ny)
        self.dx, self.dy = float(dx), float(dy)
        self.kx_vec = _wavenumbers(self.Nx, self.dx)
        self.ky_vec = _wavenumbers(self.Ny, self.dy)
        self.x_vec = self.dx * _index_vector(self.Nx)
        self.y_vec = self.dy * _index_vector(self.Ny)
        self.k = np.sqrt(self.kx_vec[:, None] ** 2 + self.ky_vec[None, :] ** 2)
        self.kx_max = float(np.max(np.abs(self.kx_vec)))
        self.ky_max = float(np.max(np.abs(self.ky_vec)))
        self.k_max = min(self.kx_max, self.ky_max)
        self.dt = None
        self.Nt = None

    @property
    def dim(self):
        return 2

    @property
    def x_size(self):
        return self.Nx * self.dx

    @property
    def y_size(self):
        return self.Ny * self.dy

    @property
    def t_array(self):
        if self.Nt is None:
            return None
        return np.arange(self.Nt) * self.dt

    def set_time(self, Nt, dt):
        """Set the number of time steps and the time step [s]."""
        self.Nt, self.dt = int(Nt), float(dt)

    def make_time(self, sound_speed, cfl=None, t_end=None):
        """Choose ``dt`` and ``Nt`` from a CFL number, as k-Wave's ``makeTime``.

        ``dt = cfl min(dx, dy) / max(c)`` (default ``cfl = 0.3``);
        ``t_end`` defaults to the time for a wave at ``min(c)`` to cross the
        grid diagonal; ``Nt = floor(t_end / dt) + 1``.
        Returns ``(t_array, dt)``.
        """
        c = np.asarray(sound_speed, dtype=float)
        if cfl is None:
            cfl = CFL_DEFAULT
        if t_end is None:
            t_end = np.hypot(self.x_size, self.y_size) / c.min()
        self.dt = float(cfl * min(self.dx, self.dy) / c.max())
        self.Nt = int(np.floor(t_end / self.dt)) + 1
        return self.t_array, self.dt


def _index_vector(n):
    """Integer offsets from the centre point: -n/2 ... n/2-1 (even), -(n-1)/2 ... (n-1)/2 (odd)."""
    return np.arange(n, dtype=float) - (n // 2)


def _wavenumbers(n, d):
    """Wavenumber vector [rad/m] in k-Wave (fftshift) order."""
    return (2 * np.pi / d) * (_index_vector(n) / n)
