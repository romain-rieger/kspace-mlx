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

Default since Phase 6a (``RADIAL_DTT``): the same operators on the basis of these
odd harmonics, with DCT-II/III/IV and DST-IV of length Ny (``docs/formulation.md`` §5).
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

# Phase 6a (docs/progress/phase-6.md, D1-D3): radial transforms by DCT/DST of length Ny on
# the odd-harmonic basis instead of FFTs of the 4 Ny mirrored field. Same linear maps in
# exact arithmetic; at the target size the time step is 1.5-2.2 times faster on the GPU.
# The switch is kept for the equivalence tests (False: mirrored-FFT path of Phase 4-5).
RADIAL_DTT = True


class RealToRealTransforms:
    """DCT-II, DCT-III, DCT-IV and DST-IV along axis 1 (length N), scipy.fft normalisation.

    Each transform is a twiddled DFT of length 2 N of the zero-padded input (any N):
    dct2(x)_k = 2 Re[e^{-i pi k/2N} D_k(x)],  dct3(x)_k = 2 Re[D_k(x' w)],
    dct4(x)_k = 2 Re[e^{-i pi (2k+1)/4N} D_k(x w)],  dst4(x)_k = -2 Im[e^{-i pi (2k+1)/4N} D_k(x w)],
    with D_k the DFT of length 2 N (k < N), w_n = e^{-i pi n/2N} and x' = x with x_0 halved.
    """

    def __init__(self, be, N):
        self.be, self.xp, self.N = be, be.xp, N
        n = np.arange(N)
        self.w_pre = be.asarray(np.exp(-1j * np.pi * n / (2 * N))[None, :])
        self.w_post2 = be.asarray(np.exp(-1j * np.pi * n / (2 * N))[None, :])
        self.w_post4 = be.asarray(np.exp(-1j * np.pi * (2 * n + 1) / (4 * N))[None, :])
        half0 = np.ones(N)
        half0[0] = 0.5
        self.half0 = be.asarray(half0[None, :])

    def _dft2n(self, z):
        xp = self.xp
        z = z.astype(self.be.complex_dtype)
        pad = xp.zeros(z.shape, dtype=z.dtype)
        return self.be.fft(xp.concatenate([z, pad], axis=1), 1)[:, : self.N]

    def dct2(self, x):
        return 2 * self.xp.real(self.w_post2 * self._dft2n(x))

    def dct3(self, x):
        return 2 * self.xp.real(self._dft2n(x * self.half0 * self.w_pre))

    def dct4(self, x):
        return 2 * self.xp.real(self.w_post4 * self._dft2n(x * self.w_pre))

    def dst4(self, x):
        return -2 * self.xp.imag(self.w_post4 * self._dft2n(x * self.w_pre))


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
        self.dtt = RADIAL_DTT
        if self.dtt:
            # Odd harmonics m = 2q + 1 of the 4 Ny grid (FFT order: columns 1, 3, ..., 2 Ny - 1).
            # Factor 1/Ny: coefficients a = dct3(f) / Ny (nodes), b = dst4(f) / Ny, c = dct4(f) / Ny
            # (staggered); values f = dct2(a) / 2 (nodes), dst4(b) / 2 (staggered).
            N = grid.Ny
            kap_q = kap[:, 1 : 2 * N : 2] / N
            k_q = ((2 * np.arange(N) + 1) * np.pi / (2 * N * grid.dy))[None, :]
            self.t = RealToRealTransforms(be, N)
            self.ddx_pos = be.asarray(shift_derivative(ext.kx_vec, ext.dx, +1)[:, None] * kap_q)
            self.ddx_neg = be.asarray(shift_derivative(ext.kx_vec, ext.dx, -1)[:, None] * kap_q)
            self.ddr_pos = be.asarray(-k_q * kap_q)  # d/dr of cos(k r) at r + dr/2: -k sin
            self.ddr_neg = be.asarray(k_q * kap_q)  # d/dr of sin(k (r + dr/2)) at r: k cos
            self.shift_neg = be.asarray(kap_q)  # cos(k (r + dr/2)) moved to r: cos(k r)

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

    # DCT/DST path: radial transform first (real data), then the FFT along x.
    _FWD = {"p": "dct3", "ur": "dst4", "ur_over_r": "dct4"}
    _BACK = {"p": "dct2", "ur": "dst4"}

    def _fwd(self, f, kind):
        return self.be.fft(getattr(self.t, self._FWD[kind])(f), 0)

    def _bwd(self, f_k, kind):
        return getattr(self.t, self._BACK[kind])(self.xp.real(self.be.ifft(f_k, 0))) / 2

    def grad_p(self, p):
        if self.dtt:
            p_k = self._fwd(p, "p")
            return self._bwd(self.ddx_pos * p_k, "p"), self._bwd(self.ddr_pos * p_k, "ur")
        p_k = self._fft(p, "p")
        return self._back(self.ddx_pos * p_k), self._back(self.ddr_pos * p_k)

    def div_u(self, u_x, u_r):
        if self.dtt:
            dux = self._bwd(self.ddx_neg * self._fwd(u_x, "p"), "p")
            dur = self._bwd(self.ddr_neg * self._fwd(u_r, "ur") + self.shift_neg * self._fwd(u_r * self.inv_r_sg, "ur_over_r"), "p")
            return dux, dur
        dux = self._back(self.ddx_neg * self._fft(u_x, "p"))
        dur = self._back(self.ddr_neg * self._fft(u_r, "ur") + self.shift_neg * self._fft(u_r * self.inv_r_sg, "ur_over_r"))
        return dux, dur

    def prepare_correction(self):
        sk = source_kappa(self._ext, self._c_ref, self._dt)
        if self.dtt:
            sk = sk[:, 1 : 2 * self.Ny : 2] / self.Ny
        self._src_kappa = self.be.asarray(sk)

    def correct(self, mat, field):
        kind = "ur" if field == "uy" else "p"
        if self.dtt:
            return self._bwd(self._src_kappa * self._fwd(mat, kind), kind)
        return self._back(self._src_kappa * self._fft(mat, kind))
