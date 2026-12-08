"""2D Cartesian k-space pseudospectral solver, equivalent to k-Wave's ``kspaceFirstOrder2D``.

Phase 1 scope: homogeneous, linear, lossless medium; initial pressure source
``p0``; recording of ``p`` and ``p_final``.

Scheme (``docs/formulation.md`` §2-§4; Treeby & Cox, J. Biomed. Opt. 15(2)
2010; Tabei, Mast & Waag, JASA 111(1) 2002). Pressure and density at integer
time steps, particle velocity at half steps, velocity on grids staggered by
``+dx/2`` (``u_x``) and ``+dy/2`` (``u_y``). For each step n -> n+1:

    u_x  = pml_x'  (pml_x'  u_x  - dt/rho0 F^-1{ i kx e^{+i kx dx/2} kappa F p })
    rho_x = pml_x  (pml_x  rho_x - dt rho0 F^-1{ i kx e^{-i kx dx/2} kappa F u_x })
    (same along y)
    p = c0^2 (rho_x + rho_y)

with ``kappa = sinc(c_ref |k| dt / 2)`` and ``pml'`` the PML factor on the
staggered grid. Initial condition (step 0): ``p = p0``, ``rho_x = rho_y =
p0 / (2 c0^2)``, ``u_xi(-dt/2) = +(dt / (2 rho0)) d p0 / d xi`` on the
staggered grid, which gives zero velocity at t = 0 (``u(dt/2) = -u(-dt/2)``).
The first recorded sample is ``p0`` at t = 0.
"""

import numpy as np

from .backend import get_backend
from .filters import smooth
from .grid import KGrid
from .operators import kappa as make_kappa
from .operators import shift_derivative
from .pml import pml_profile
from .sensor import SensorRecorder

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
    * ``medium``: ``sound_speed`` [m/s] and ``density`` [kg/m^3], scalars in
      Phase 1; optional ``sound_speed_ref``: a value [m/s] or ``'max'``
      (default), ``'min'``, ``'mean'`` of ``sound_speed``, as in k-Wave;
    * ``source``: ``p0`` [Pa], array of shape ``(Nx, Ny)``;
    * ``sensor``: ``mask`` (binary, ``(Nx, Ny)``) and optional ``record``
      (``'p'``, ``'p_final'``, or a tuple of them; default ``('p',)``).

    Keyword options (k-Wave optional inputs ``PMLSize``, ``PMLAlpha``,
    ``PMLInside``, ``Smooth``): ``pml_size`` and ``pml_alpha`` are scalars or
    ``(x, y)`` pairs. ``backend`` is ``'numpy'`` (float64) or ``'mlx'`` (float32, GPU).

    Returns a dict of numpy arrays: ``p`` of shape ``(n_sensor_points, Nt)``
    (points in MATLAB column-major order) and/or ``p_final`` of shape ``(Nx, Ny)``.
    """
    be = get_backend(backend) if isinstance(backend, str) else backend
    xp = be.xp

    if kgrid.dt is None or kgrid.Nt is None:
        raise ValueError("kgrid.dt and kgrid.Nt must be set (make_time or set_time)")
    dt, Nt = kgrid.dt, kgrid.Nt

    c0 = _scalar(_get(medium, "sound_speed"), "medium.sound_speed")
    rho0 = _scalar(_get(medium, "density"), "medium.density")
    c_ref = _sound_speed_ref(_get(medium, "sound_speed_ref", None), _get(medium, "sound_speed"))

    p0 = np.asarray(_get(source, "p0"), dtype=float)
    mask = np.asarray(_get(sensor, "mask")) != 0
    record = _get(sensor, "record", ("p",))
    record = (record,) if isinstance(record, str) else tuple(record)
    user_shape = (kgrid.Nx, kgrid.Ny)
    if p0.shape != user_shape or mask.shape != user_shape:
        raise ValueError(f"source.p0 and sensor.mask must have shape {user_shape}")

    pml_x_size, pml_y_size = _pair(pml_size, int)
    pml_x_alpha, pml_y_alpha = _pair(pml_alpha, float)
    for size, n, axis in ((pml_x_size, kgrid.Nx, "x"), (pml_y_size, kgrid.Ny, "y")):
        if size < 0:
            raise ValueError(f"pml_size must be >= 0 (got {size} along {axis})")
        if pml_inside and 2 * size >= n:
            raise ValueError(
                f"pml_size = {size} along {axis} leaves no interior point in a grid of {n} points "
                "with pml_inside=True (2 * pml_size must be less than the grid size)"
            )

    # Smoothing acts on the user grid, before any expansion (as in k-Wave).
    if smooth_p0:
        p0 = smooth(p0, restore_max=True)

    if pml_inside:
        grid, final_region = kgrid, None
    else:
        # PML outside the user grid: enlarge the grid by pml_size on each side.
        grid = KGrid(kgrid.Nx + 2 * pml_x_size, kgrid.dx, kgrid.Ny + 2 * pml_y_size, kgrid.dy)
        pad = ((pml_x_size, pml_x_size), (pml_y_size, pml_y_size))
        p0 = np.pad(p0, pad)
        mask = np.pad(mask, pad)
        final_region = (
            slice(pml_x_size, pml_x_size + kgrid.Nx),
            slice(pml_y_size, pml_y_size + kgrid.Ny),
        )
    Nx, Ny = grid.Nx, grid.Ny

    # Operators, built once in float64 on the host, then cast to the backend.
    kap = make_kappa(grid, c_ref, dt)
    ddx_pos = be.asarray(shift_derivative(grid.kx_vec, grid.dx, +1)[:, None] * kap)
    ddx_neg = be.asarray(shift_derivative(grid.kx_vec, grid.dx, -1)[:, None] * kap)
    ddy_pos = be.asarray(shift_derivative(grid.ky_vec, grid.dy, +1)[None, :] * kap)
    ddy_neg = be.asarray(shift_derivative(grid.ky_vec, grid.dy, -1)[None, :] * kap)
    pml_x = be.asarray(pml_profile(Nx, grid.dx, dt, c_ref, pml_x_size, pml_x_alpha, False)[:, None])
    pml_x_sg = be.asarray(pml_profile(Nx, grid.dx, dt, c_ref, pml_x_size, pml_x_alpha, True)[:, None])
    pml_y = be.asarray(pml_profile(Ny, grid.dy, dt, c_ref, pml_y_size, pml_y_alpha, False)[None, :])
    pml_y_sg = be.asarray(pml_profile(Ny, grid.dy, dt, c_ref, pml_y_size, pml_y_alpha, True)[None, :])

    axes = (0, 1)

    def deriv(op, f_k):
        return xp.real(be.ifftn(op * f_k, axes))

    recorder = SensorRecorder(be, mask, Nt, record=record, final_region=final_region)

    # Initial state (time step 0).
    p = be.asarray(p0)
    rho_x = p / (2 * c0**2)
    rho_y = p / (2 * c0**2)
    p_k = be.fftn(p, axes)
    u_x = (dt / (2 * rho0)) * deriv(ddx_pos, p_k)
    u_y = (dt / (2 * rho0)) * deriv(ddy_pos, p_k)
    recorder.record(0, p)
    be.eval(p, rho_x, rho_y, u_x, u_y, *recorder.buffers())

    for n in range(1, Nt):
        p_k = be.fftn(p, axes)
        u_x = pml_x_sg * (pml_x_sg * u_x - (dt / rho0) * deriv(ddx_pos, p_k))
        u_y = pml_y_sg * (pml_y_sg * u_y - (dt / rho0) * deriv(ddy_pos, p_k))
        rho_x = pml_x * (pml_x * rho_x - (dt * rho0) * deriv(ddx_neg, be.fftn(u_x, axes)))
        rho_y = pml_y * (pml_y * rho_y - (dt * rho0) * deriv(ddy_neg, be.fftn(u_y, axes)))
        p = c0**2 * (rho_x + rho_y)
        recorder.record(n, p)
        be.eval(p, rho_x, rho_y, u_x, u_y, *recorder.buffers())

    return recorder.result()


def _get(obj, name, default=...):
    if isinstance(obj, dict):
        value = obj.get(name, default)
    else:
        value = getattr(obj, name, default)
    if value is ...:
        raise ValueError(f"missing required field {name!r}")
    return value


def _sound_speed_ref(value, sound_speed):
    """Reference sound speed c_ref: a number, or 'max' (k-Wave default), 'min', 'mean'."""
    c = np.asarray(sound_speed, dtype=float)
    if value is None or (isinstance(value, str) and value == "max"):
        return float(c.max())
    if isinstance(value, str):
        if value == "min":
            return float(c.min())
        if value == "mean":
            return float(c.mean())
        raise ValueError(f"medium.sound_speed_ref: unknown keyword {value!r} (expected 'max', 'min' or 'mean')")
    return float(value)


def _scalar(value, name):
    arr = np.asarray(value, dtype=float)
    if arr.size != 1:
        raise NotImplementedError(f"{name}: heterogeneous media are not supported yet (Phase 2)")
    return float(arr.reshape(()))


def _pair(value, cast):
    arr = np.atleast_1d(np.asarray(value))
    if arr.size == 1:
        return cast(arr[0]), cast(arr[0])
    if arr.size == 2:
        return cast(arr[0]), cast(arr[1])
    raise ValueError("expected a scalar or an (x, y) pair")
