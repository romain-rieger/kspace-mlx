"""2D Cartesian k-space pseudospectral solver, equivalent to k-Wave's ``kspaceFirstOrder2D``.

Scope: homogeneous or heterogeneous media (``sound_speed``, ``density``,
``alpha_coeff``, ``BonA`` maps), lossless, with Stokes (§6.1) or power-law (§6.2)
absorption, linear or nonlinear (§7); initial pressure ``p0`` or time-varying pressure / velocity sources (§4); all the sensor outputs of §4.

Scheme (``docs/formulation.md`` §2-§4; Treeby & Cox, J. Biomed. Opt. 15(2)
2010; Tabei, Mast & Waag, JASA 111(1) 2002). Pressure and density at integer
time steps, particle velocity at half steps, velocity on grids staggered by
``+dx/2`` (``u_x``) and ``+dy/2`` (``u_y``). For each step n -> n+1:

    u_x  = pml_x'  (pml_x'  u_x  - dt/rho0_sgx F^-1{ i kx e^{+i kx dx/2} kappa F p })
    rho_x = pml_x  (pml_x  rho_x - dt rho0 F^-1{ i kx e^{-i kx dx/2} kappa F u_x })
    (same along y)
    p = c0^2 (rho_x + rho_y [+ tau rho0 (dux/dx + duy/dy)])   (Stokes, tau = -2 alpha0 c0)

Power-law absorption (§6.2) and nonlinearity (§7) add their terms to the last two lines.

with rho0_sgx, rho0_sgy the density on the staggered grids (§1), ``kappa =
sinc(c_ref |k| dt / 2)`` with c_ref = max(c0) by default, and ``pml'`` the PML
factor on the staggered grid. Initial condition (step 0): ``p = p0``, ``rho_x = rho_y =
p0 / (2 c0^2)``, ``u_xi(-dt/2) = +(dt / (2 rho0_sgxi)) d p0 / d xi`` on the
staggered grid, which gives zero velocity at t = 0 (``u(dt/2) = -u(-dt/2)``).
The first recorded sample is ``p0`` at t = 0.
"""

import warnings

import numpy as np

from .backend import get_backend
from .filters import smooth
from .grid import KGrid
from .medium import prepare_medium, staggered_density
from .operators import kappa as make_kappa
from .operators import shift_derivative
from .pml import pml_profile
from .sensor import SensorRecorder
from .source import prepare_source, source_kappa

PML_SIZE_DEFAULT = 20  # grid points, k-Wave default in 2D
PML_ALPHA_DEFAULT = 2.0  # k-Wave default


def kspace_first_order_2d(
    kgrid,
    medium,
    source,
    sensor,
    *,
    backend="numpy",
    pml_size=PML_SIZE_DEFAULT,
    pml_alpha=PML_ALPHA_DEFAULT,
    pml_inside=True,
    smooth_p0=True,
):
    """Run a 2D simulation and return the sensor data.

    Parameters (k-Wave names; dicts or objects with attributes):

    * ``kgrid``: :class:`~kspace_mlx.grid.KGrid` with ``dt`` and ``Nt`` set;
    * ``medium``: ``sound_speed`` [m/s] and ``density`` [kg/m^3], scalars or
      ``(Nx, Ny)`` maps (docs/formulation.md §1); optional absorption
      ``alpha_coeff`` [dB/(MHz^y cm)], scalar or map, with ``alpha_power`` = y:
      power law (§6.2; ``alpha_mode`` = ``'no_absorption'`` / ``'no_dispersion'``,
      ``alpha_sign``, ``alpha_filter``), or Stokes absorption (y = 2, §6.1) with
      ``alpha_mode = 'stokes'`` (``alpha_power`` other than 2 is ignored with a
      warning); optional ``sound_speed_ref``: a value [m/s] or ``'max'``
      (default), ``'min'``, ``'mean'`` of ``sound_speed``, as in k-Wave.
      ``BonA``: its presence selects the nonlinear equations (§7), as in k-Wave;
    * ``source`` (§4, :mod:`kspace_mlx.source`): ``p0`` [Pa], array of shape
      ``(Nx, Ny)``; and/or time-varying sources ``p_mask``, ``p`` [Pa],
      ``p_mode`` and ``u_mask``, ``ux``, ``uy`` [m/s], ``u_mode`` (modes
      ``'additive'``, ``'additive-no-correction'``, ``'dirichlet'``). ``p0`` and
      ``p`` cannot be used together (as in k-Wave). A free surface is a
      Dirichlet pressure source with ``p = 0`` on cells with
      ``alpha_coeff = 0``;
    * ``sensor``: ``mask`` (binary, ``(Nx, Ny)``), optional ``record`` (a
      k-Wave name or a tuple of them, see :mod:`kspace_mlx.sensor`; default
      ``('p',)``) and ``record_start_index`` (1-based, default 1).

    Keyword options (k-Wave optional inputs ``PMLSize``, ``PMLAlpha``,
    ``PMLInside``, ``Smooth``): ``pml_size`` and ``pml_alpha`` are scalars or
    ``(x, y)`` pairs. ``backend`` is ``'numpy'`` (float64) or ``'mlx'`` (float32, GPU).

    Returns a dict of numpy arrays with k-Wave output names (``p``, ``p_max``,
    ``ux_non_staggered``, ``Ix_avg``, ``p_final``…, see :mod:`kspace_mlx.sensor`);
    time series have shape ``(n_sensor_points, Nt - record_start_index + 1)``,
    points in MATLAB column-major order.
    """
    be = get_backend(backend) if isinstance(backend, str) else backend

    if kgrid.dt is None or kgrid.Nt is None:
        raise ValueError("kgrid.dt and kgrid.Nt must be set (make_time or set_time)")
    dt, Nt = kgrid.dt, kgrid.Nt

    med, p0, mask, record, source_masks = check_inputs(kgrid, medium, source, sensor)
    c_ref = med.c_ref

    pml_x_size, pml_y_size = _pair(pml_size, int)
    pml_x_alpha, pml_y_alpha = _pair(pml_alpha, float)
    for size, n, axis in ((pml_x_size, kgrid.Nx, "x"), (pml_y_size, kgrid.Ny, "y")):
        if size < 0:
            raise ValueError(f"pml_size must be >= 0 (got {size} along {axis})")
        if pml_inside and 2 * size > n:
            raise ValueError(
                f"pml_size = {size} along {axis} overlaps itself in a grid of {n} points "
                "with pml_inside=True (2 * pml_size must not exceed the grid size, as in k-Wave)"
            )

    # Smoothing acts on the user grid, before any expansion (as in k-Wave).
    if smooth_p0 and p0 is not None:
        p0 = smooth(p0, restore_max=True)

    if pml_inside:
        grid, final_region = kgrid, None
    else:
        # PML outside the user grid: enlarge the grid by pml_size on each side.
        grid = KGrid(kgrid.Nx + 2 * pml_x_size, kgrid.dx, kgrid.Ny + 2 * pml_y_size, kgrid.dy)
        pad = ((pml_x_size, pml_x_size), (pml_y_size, pml_y_size))
        p0 = None if p0 is None else np.pad(p0, pad)
        mask = np.pad(mask, pad)
        source_masks = {k: np.pad(m, pad) for k, m in source_masks.items()}
        med = med.extended(pml_x_size, pml_y_size)  # medium maps: edge values replicated
        final_region = (
            slice(pml_x_size, pml_x_size + kgrid.Nx),
            slice(pml_y_size, pml_y_size + kgrid.Ny),
        )
    Nx, Ny = grid.Nx, grid.Ny

    ops = CartesianOperators(be, grid, c_ref, dt)
    pml = (
        be.asarray(pml_profile(Nx, grid.dx, dt, c_ref, pml_x_size, pml_x_alpha, False)[:, None]),
        be.asarray(pml_profile(Nx, grid.dx, dt, c_ref, pml_x_size, pml_x_alpha, True)[:, None]),
        be.asarray(pml_profile(Ny, grid.dy, dt, c_ref, pml_y_size, pml_y_alpha, False)[None, :]),
        be.asarray(pml_profile(Ny, grid.dy, dt, c_ref, pml_y_size, pml_y_alpha, True)[None, :]),
    )
    return time_loop(be, grid, dt, Nt, med, ops, pml, source, source_masks, p0, mask, record, final_region, sensor)



def check_inputs(kgrid, medium, source, sensor):
    """Check the user inputs on the user grid; return ``(medium, p0, mask, record, source_masks)``."""
    med = prepare_medium(medium, (kgrid.Nx, kgrid.Ny))
    if med.alpha_coeff is not None and _get(source, "p_mode", None) == "dirichlet":
        p_mask = _get(source, "p_mask", None)
        alpha = np.broadcast_to(np.asarray(med.alpha_coeff, dtype=float), (kgrid.Nx, kgrid.Ny))
        p_mask = None if p_mask is None else np.asarray(p_mask, dtype=bool)
        if p_mask is not None and p_mask.shape == alpha.shape and np.any(alpha[p_mask] > 0):
            warnings.warn(
                "Dirichlet pressure source on cells with alpha_coeff > 0: the absorption term of the equation "
                "of state is added to the imposed pressure there (as in k-Wave); set alpha_coeff = 0 on a free surface "
                "(docs/formulation.md §4)", UserWarning, stacklevel=3)

    user_shape = (kgrid.Nx, kgrid.Ny)
    p0 = _get(source, "p0", None)
    p0 = None if p0 is None else np.asarray(p0, dtype=float)
    mask = np.asarray(_get(sensor, "mask")) != 0
    record = _get(sensor, "record", ("p",))
    record = (record,) if isinstance(record, str) else tuple(record)
    if mask.shape != user_shape or (p0 is not None and p0.shape != user_shape):
        raise ValueError(f"source.p0 and sensor.mask must have shape {user_shape}")
    if p0 is not None and _get(source, "p", None) is not None:
        raise ValueError("source.p0 and source.p can't be defined in the same simulation (as in k-Wave)")
    source_masks = {}
    for name in ("p_mask", "u_mask"):
        m = _get(source, name, None)
        if m is not None:
            m = np.asarray(m) != 0
            if m.shape != user_shape:
                raise ValueError(f"source.{name} must have shape {user_shape}")
            source_masks[name] = m

    return med, p0, mask, record, source_masks

class CartesianOperators:
    """Spectral operators of the 2D Cartesian scheme (periodic FFTs), with kappa applied.

    ``grad_p(p)`` returns dp/dx at x + dx/2 and dp/dy at y + dy/2; ``div_u(u_x, u_y)``
    returns du_x/dx and du_y/dy back on the regular grid; ``correct(mat, field)``
    applies the k-space source correction to an additive source term (docs/formulation.md §2, §4).
    """

    def __init__(self, be, grid, c_ref, dt):
        self.be, self.xp = be, be.xp
        kap = make_kappa(grid, c_ref, dt)
        self.ddx_pos = be.asarray(shift_derivative(grid.kx_vec, grid.dx, +1)[:, None] * kap)
        self.ddx_neg = be.asarray(shift_derivative(grid.kx_vec, grid.dx, -1)[:, None] * kap)
        self.ddy_pos = be.asarray(shift_derivative(grid.ky_vec, grid.dy, +1)[None, :] * kap)
        self.ddy_neg = be.asarray(shift_derivative(grid.ky_vec, grid.dy, -1)[None, :] * kap)
        self._grid, self._c_ref, self._dt = grid, c_ref, dt
        self._src_kappa = None

    def _deriv(self, op, f_k):
        return self.xp.real(self.be.ifftn(op * f_k, (0, 1)))

    def grad_p(self, p):
        p_k = self.be.fftn(p, (0, 1))
        return self._deriv(self.ddx_pos, p_k), self._deriv(self.ddy_pos, p_k)

    def div_u(self, u_x, u_y):
        be = self.be
        return self._deriv(self.ddx_neg, be.fftn(u_x, (0, 1))), self._deriv(self.ddy_neg, be.fftn(u_y, (0, 1)))

    def prepare_correction(self):
        self._src_kappa = self.be.asarray(source_kappa(self._grid, self._c_ref, self._dt))

    def correct(self, mat, field):
        be = self.be
        return self.xp.real(be.ifftn(self._src_kappa * be.fftn(mat, (0, 1)), (0, 1)))


def fractional_laplacians(grid, y, alpha_filter=None):
    """k^(y-2) and k^(y-1) in FFT order, infinite values (k = 0) set to 0 (docs/formulation.md §6.2).

    ``alpha_filter``: centred k-space filter multiplying both (k-Wave ``medium.alpha_filter``).
    """
    out = []
    for exponent in (y - 2, y - 1):
        with np.errstate(divide="ignore"):
            m = np.power(np.asarray(grid.k, dtype=float), exponent)
        m[np.isinf(m)] = 0
        if alpha_filter is not None:
            m = m * alpha_filter
        out.append(np.fft.ifftshift(m))
    return out


# Phase 5 (docs/progress/phase-5.md, B2-B3): the source-free parts of the time step
# are compiled with the backend's ``compile`` (``mx.compile`` on mlx: fused element-wise
# kernels; a no-op on numpy). The switch is kept for the equivalence tests.
COMPILE_STEP = True
# An additive source with one signal for all its points injects s(n) M, where
# M = correct(mask) is computed once: the k-space source correction is linear, so
# correct(s(n) mask) = s(n) correct(mask). Saves a forward and an inverse FFT per step.
PRECOMPUTED_SOURCE_CORRECTION = True

# Phase 6a (docs/progress/phase-6.md, L1): an additive source with one signal per point
# whose signal matrix S has a small numerical rank K is factorised once, S = U W; then
# correct(scatter(S[:, n])) = sum_k W[k, n] correct(scatter(U[:, k])) (linearity): K
# corrected masks replace a forward and an inverse FFT per step when K <= LOW_RANK_MAX.
LOW_RANK_SOURCE_CORRECTION = True
LOW_RANK_MAX = 8


def low_rank_factors(signal, k_max=LOW_RANK_MAX, oversampling=4):
    """(U, W) with ``signal = U @ W`` to rounding, U of K <= ``k_max`` orthonormal columns,
    or None if the numerical rank exceeds ``k_max``. Rank: singular values above
    max(shape) eps sigma_1 (float64, host).

    The n_points x Nt matrix S is never factorised whole (cost n^2 Nt, memory n Nt):
    its range is sampled by l = k_max + 1 + ``oversampling`` Gaussian directions,
    Q = orth(S Omega), and only the l x Nt matrix Q^T S goes through an SVD
    (randomised range finder, Halko, Martinsson & Tropp, SIAM Rev. 53(2), 2011, §4).
    If rank(S) <= k_max < l, range(S Omega) = range(S) with probability one and the
    factors are exact to rounding; a residual check guards the acceptance. Cost O(n Nt l).
    """
    s = np.asarray(signal, dtype=float)
    n, length = s.shape
    l = k_max + 1 + oversampling
    if min(n, length) <= l:
        u, sv, vt = np.linalg.svd(s, full_matrices=False)
    else:
        omega = np.random.default_rng(0).standard_normal((length, l))
        q, _ = np.linalg.qr(s @ omega)
        ub, sv, vt = np.linalg.svd(q.T @ s, full_matrices=False)
        u = q @ ub
    if sv.size == 0 or sv[0] == 0:
        return None
    tol = max(s.shape) * np.finfo(float).eps
    k = int(np.count_nonzero(sv > tol * sv[0]))
    if k > k_max:
        return None
    U, W = u[:, :k], sv[:k, None] * vt[:k]
    # residual ||S - U W||_F, by blocks of columns (no n x Nt temporary)
    block = max(1, (1 << 22) // max(n, 1))
    res2 = sum(np.sum((s[:, j:j + block] - U @ W[:, j:j + block]) ** 2) for j in range(0, length, block))
    if np.sqrt(res2) > tol * np.linalg.norm(s):
        return None
    return U, W


def time_loop(be, grid, dt, Nt, med, ops, pml, source, source_masks, p0, mask, record, final_region, sensor):
    """Time stepping shared by the Cartesian and axisymmetric solvers (docs/formulation.md §2-§4).

    ``ops`` provides the spectral operators (:class:`CartesianOperators` or the
    axisymmetric ones), ``pml`` the factors ``(pml_x, pml_x_sg, pml_y, pml_y_sg)``
    already on the device; ``med`` is the medium on the computational grid.
    """
    xp = be.xp
    Nx, Ny = grid.Nx, grid.Ny
    pml_x, pml_x_sg, pml_y, pml_y_sg = pml

    # Medium on the computational grid: scalars stay Python floats, maps go to
    # the device; rho0 on the staggered grids by linear interpolation.
    def dev(v):
        return float(v) if np.ndim(v) == 0 else be.asarray(v)

    c0_host = med.c0
    rho0 = dev(med.rho0)
    rho0_sgx, rho0_sgy = dev(staggered_density(med.rho0, 0)), dev(staggered_density(med.rho0, 1))
    c0_sq = dev(np.asarray(med.c0) ** 2)
    bona = None if med.BonA is None else dev(med.BonA)
    # Absorption (docs/formulation.md §6): Stokes, local, or power law with the
    # fractional Laplacians k^(y-2), k^(y-1) applied in k-space.
    tau = tau_rho0 = None
    if med.tau is not None:
        if med.stokes:
            tau = tau_rho0 = dev(med.tau * np.asarray(med.rho0))
        else:
            tau, eta = dev(med.tau), dev(med.eta)
            nabla1, nabla2 = (be.asarray(m) for m in fractional_laplacians(grid, med.alpha_power, med.alpha_filter))

    # Time-varying sources: scaled on the host (float64), then cast.
    src_in = {k: _get(source, k, None) for k in ("p", "p_mode", "ux", "uy", "u_mode")}
    src_in = {k: v for k, v in src_in.items() if v is not None}  # absent: k-Wave defaults
    src_in.update(source_masks)
    sources = prepare_source(src_in, grid, c0_host, dt)
    if p0 is None and sources.p is None and sources.ux is None and sources.uy is None:
        warnings.warn("no source defined (p0, p, ux, uy): the field stays zero", UserWarning, stacklevel=3)
    if any(s is not None and s.mode == "additive" for s in (sources.p, sources.ux, sources.uy)):
        ops.prepare_correction()
    terms = {k: _DeviceTerm(be, getattr(sources, k)) for k in ("p", "ux", "uy") if getattr(sources, k) is not None}

    def apply(term, field, n, name):
        """Inject source ``term`` into ``field`` at 0-based step ``n`` (if active)."""
        if n >= term.length:
            return field
        values = term.values(n)
        if term.mode == "dirichlet":
            flat = field.reshape(-1)
            flat[term.flat_index] = values
            return flat.reshape(field.shape)
        if term.mode == "additive-no-correction":
            flat = field.reshape(-1)
            flat[term.flat_index] = flat[term.flat_index] + values
            return flat.reshape(field.shape)
        if name in corrected_masks:
            return field + values * corrected_masks[name]
        if name in low_rank_masks:
            masks, weights = low_rank_masks[name]
            for k, m in enumerate(masks):
                field = field + weights[k, n] * m
            return field
        return field + ops.correct(_scatter(term.flat_index, values, field.shape), name)

    def _scatter(index, values, shape):
        mat = xp.zeros(shape, dtype=be.real_dtype).reshape(-1)
        mat[index] = values
        return mat.reshape(shape)

    recorder = SensorRecorder(
        be, mask, Nt, record=record, final_region=final_region, grid=grid,
        record_start_index=int(_get(sensor, "record_start_index", 1)),
    )

    # State at rest; step 0 is computed like the others, then p0 (if any)
    # overrides it, as in k-Wave.
    zeros = lambda: xp.zeros((Nx, Ny), dtype=be.real_dtype)  # noqa: E731
    p, rho_x, rho_y, u_x, u_y = zeros(), zeros(), zeros(), zeros(), zeros()
    p0_dev = None if p0 is None else be.asarray(p0)  # on the device before the loop

    # Corrected source masks (PRECOMPUTED_SOURCE_CORRECTION), after every host-to-device copy.
    corrected_masks = {}
    if PRECOMPUTED_SOURCE_CORRECTION:
        for name, term in terms.items():
            if term.mode == "additive" and term.single:
                corrected_masks[name] = be.eval(ops.correct(_scatter(term.flat_index, 1.0, (Nx, Ny)), name))
    low_rank_masks = {}
    if LOW_RANK_SOURCE_CORRECTION:
        for name, term in terms.items():
            if term.mode == "additive" and not term.single and term.factors is not None:
                u, w = term.factors
                masks = [be.eval(ops.correct(_scatter(term.flat_index, u[:, k], (Nx, Ny)), name)) for k in range(u.shape[1])]
                low_rank_masks[name] = (masks, w)

    def _update_u(p, u_x, u_y):
        dp_dx, dp_dy = ops.grad_p(p)
        return (pml_x_sg * (pml_x_sg * u_x - (dt / rho0_sgx) * dp_dx),
                pml_y_sg * (pml_y_sg * u_y - (dt / rho0_sgy) * dp_dy))

    def _update_rho(u_x, u_y, rho_x, rho_y):
        dux_dx, duy_dy = ops.div_u(u_x, u_y)
        # nonlinear mass conservation (§7): rho0 -> 2 rho + rho0, rho of the previous step
        mass = rho0 if bona is None else 2 * (rho_x + rho_y) + rho0
        return (pml_x * (pml_x * rho_x - (dt * mass) * dux_dx),
                pml_y * (pml_y * rho_y - (dt * mass) * duy_dy), dux_dx, duy_dy)

    def _pressure(rho_x, rho_y, dux_dx, duy_dy):
        rho = rho_x + rho_y
        total = rho if bona is None else rho + bona * rho * rho / (2 * rho0)  # §7
        if tau is None:
            return c0_sq * total
        if med.stokes:
            return c0_sq * (total + tau_rho0 * (dux_dx + duy_dy))
        return c0_sq * (total + tau * _spectral(nabla1, rho0 * (dux_dx + duy_dy)) - eta * _spectral(nabla2, rho))

    def _spectral(multiplier, f):
        return xp.real(be.ifftn(multiplier * be.fftn(f, (0, 1)), (0, 1)))

    if COMPILE_STEP:
        _update_u, _update_rho, _pressure = be.compile(_update_u), be.compile(_update_rho), be.compile(_pressure)
    update_u, update_rho, pressure = _update_u, _update_rho, _pressure

    for n in range(Nt):
        u_x, u_y = update_u(p, u_x, u_y)
        if "ux" in terms:
            u_x = apply(terms["ux"], u_x, n, "ux")
        if "uy" in terms:
            u_y = apply(terms["uy"], u_y, n, "uy")
        rho_x, rho_y, dux_dx, duy_dy = update_rho(u_x, u_y, rho_x, rho_y)
        if "p" in terms:
            rho_x = apply(terms["p"], rho_x, n, "p")
            rho_y = apply(terms["p"], rho_y, n, "p")
        p = pressure(rho_x, rho_y, dux_dx, duy_dy)
        if n == 0 and p0_dev is not None:
            p = p0_dev
            rho_x = p / (2 * c0_sq)
            rho_y = p / (2 * c0_sq)
            dp_dx, dp_dy = ops.grad_p(p)
            u_x = (dt / (2 * rho0_sgx)) * dp_dx
            u_y = (dt / (2 * rho0_sgy)) * dp_dy
        recorder.record(n, p, u_x, u_y)
        be.eval(p, rho_x, rho_y, u_x, u_y, *recorder.buffers())

    return recorder.result()



class _DeviceTerm:
    """A :class:`~kspace_mlx.source.SourceTerm` with its arrays on the backend device."""

    def __init__(self, be, term):
        self.mode, self.length = term.mode, term.length
        self.flat_index = be.asarray(term.flat_index)
        self.signal = be.asarray(term.signal)
        self.single = term.signal.shape[0] == 1
        self.factors = None  # (U, W) on the device, for LOW_RANK_SOURCE_CORRECTION
        if LOW_RANK_SOURCE_CORRECTION and term.mode == "additive" and not self.single:
            f = low_rank_factors(term.signal)
            if f is not None:
                self.factors = (be.asarray(f[0]), be.asarray(f[1]))

    def values(self, n):
        # one signal: a scalar broadcast to every point (no n_points x Nt copy)
        return self.signal[0, n] if self.single else self.signal[:, n]


def _get(obj, name, default=...):
    if isinstance(obj, dict):
        value = obj.get(name, default)
    else:
        value = getattr(obj, name, default)
    if value is ...:
        raise ValueError(f"missing required field {name!r}")
    return value


def _pair(value, cast):
    arr = np.atleast_1d(np.asarray(value))
    if arr.size == 1:
        return cast(arr[0]), cast(arr[0])
    if arr.size == 2:
        return cast(arr[0]), cast(arr[1])
    raise ValueError("expected a scalar or an (x, y) pair")
