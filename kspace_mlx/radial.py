"""Radial spectral operators of the axisymmetric scheme, WSWA symmetry computed with FFTs.

``docs/formulation.md`` §5; Treeby, Wise & Cox, JASA 148(4) 2020 (k-Wave's
``RadialSymmetry = 'WSWA-FFT'``).

Coordinates: x axial (first axis, periodic as in 2D), r = y radial (second axis),
r_j = j dr for j = 0 ... Ny - 1, staggered points r_{j+1/2}; R = Ny dr. The
fields are extended to 4 Ny points along r with the symmetries of the
axisymmetric problem: p and u_x are even about r = 0 and odd about r = R (so
zero at R, the outer boundary hidden by the PML); u_r is odd about 0 and even
about R; u_r / r is even about 0 and odd about R. Along r the extended fields
then contain only the odd harmonics (2q + 1) pi / (2R) of the 4 Ny grid, and
derivatives and half-cell shifts are taken with periodic FFTs on that grid.
"""

from .grid import KGrid
from .operators import kappa as make_kappa
from .operators import shift_derivative, shift_half_cell
from .source import source_kappa

import numpy as np

# Phase 5 (docs/progress/phase-5.md, B2-B3): FFT along x on the Nx x Ny field, before
# the mirroring along r (forward) and after the truncation to Ny columns (inverse).
# Both maps are linear and act on different axes, so they commute; the x-FFTs then
# work on a quarter of the points. The switch is kept for the equivalence tests.
AXIAL_FFT_FIRST = True


def mirror(be, f, kind):
    """Extend ``f`` (Nx, Ny) to (Nx, 4 Ny) with the WSWA symmetry of ``kind``.

    ``'p'`` (also u_x): nodes r_j, even about 0, odd about R (zero at r = R and 3R);
    ``'ur'``: staggered points, odd about 0, even about R;
    ``'ur_over_r'``: staggered points, even about 0, odd about R.
    """
    xp = be.xp
    rev = f[:, ::-1]
    if kind == "p":
        zero = xp.zeros((f.shape[0], 1), dtype=f.dtype)
        tail = f[:, :0:-1]  # f at j = Ny - 1 ... 1
        return xp.concatenate([f, zero, -tail, -f, zero, tail], axis=1)
    if kind == "ur":
        return xp.concatenate([f, rev, -f, -rev], axis=1)
    if kind == "ur_over_r":
        return xp.concatenate([f, -rev, -f, rev], axis=1)
    raise ValueError(f"unknown symmetry kind {kind!r}")


class RadialOperators:
    """Spectral operators of the axisymmetric scheme (WSWA-FFT), with kappa applied.

    Same interface as :class:`~kspace_mlx.solver2d.CartesianOperators`:
    ``grad_p(p)`` returns dp/dx at x + dx/2 and dp/dr at r + dr/2;
    ``div_u(u_x, u_r)`` returns du_x/dx and (1/r) d(r u_r)/dr = du_r/dr + u_r/r on
    the regular grid, the u_r/r term taken at the staggered points (never r = 0)
    and shifted back spectrally; ``correct(mat, field)`` applies the k-space source
    correction on the mirrored grid. kappa uses |k| of the mirrored grid.
    """

    def __init__(self, be, grid, c_ref, dt):
        self.be, self.xp = be, be.xp
        self.Ny = grid.Ny
        ext = KGrid(grid.Nx, grid.dx, 4 * grid.Ny, grid.dy)
        kap = make_kappa(ext, c_ref, dt)
        self.ddx_pos = be.asarray(shift_derivative(ext.kx_vec, ext.dx, +1)[:, None] * kap)
        self.ddx_neg = be.asarray(shift_derivative(ext.kx_vec, ext.dx, -1)[:, None] * kap)
        self.ddr_pos = be.asarray(shift_derivative(ext.ky_vec, ext.dy, +1)[None, :] * kap)
        self.ddr_neg = be.asarray(shift_derivative(ext.ky_vec, ext.dy, -1)[None, :] * kap)
        self.shift_neg = be.asarray(shift_half_cell(ext.ky_vec, ext.dy, -1)[None, :] * kap)
        self.inv_r_sg = be.asarray(1.0 / ((np.arange(grid.Ny) + 0.5) * grid.dy))[None, :]
        self._ext, self._c_ref, self._dt = ext, c_ref, dt
        self._src_kappa = None

    def _back(self, f_k):
        be = self.be
        if AXIAL_FFT_FIRST:
            return self.xp.real(be.ifft(be.ifft(f_k, 1)[:, : self.Ny], 0))
        return self.xp.real(be.ifftn(f_k, (0, 1)))[:, : self.Ny]

    def _fft(self, f, kind):
        be = self.be
        if AXIAL_FFT_FIRST:
            return be.fft(mirror(be, be.fft(f, 0), kind), 1)
        return be.fftn(mirror(be, f, kind), (0, 1))

    def grad_p(self, p):
        p_k = self._fft(p, "p")
        return self._back(self.ddx_pos * p_k), self._back(self.ddr_pos * p_k)

    def div_u(self, u_x, u_r):
        dux = self._back(self.ddx_neg * self._fft(u_x, "p"))
        dur = self._back(self.ddr_neg * self._fft(u_r, "ur") + self.shift_neg * self._fft(u_r * self.inv_r_sg, "ur_over_r"))
        return dux, dur

    def prepare_correction(self):
        self._src_kappa = self.be.asarray(source_kappa(self._ext, self._c_ref, self._dt))

    def correct(self, mat, field):
        kind = "ur" if field == "uy" else "p"
        return self._back(self._src_kappa * self._fft(mat, kind))
