"""Axisymmetric k-space pseudospectral solver, equivalent to k-Wave's ``kspaceFirstOrderAS``.

``docs/formulation.md`` §5; Treeby et al., JASA 148(4) 2020; k-Wave 1.4.1
(``RadialSymmetry = 'WSWA-FFT'``, its default).

Coordinates follow k-Wave: the first array axis is x (axial), the second is
r = y >= 0 (radial), with the axis on the first column (r_j = j dr). The
equations are those of the 2D solver with ``du_r/dr`` replaced by
``(1/r) d(r u_r)/dr`` in the mass equation for rho_r; the radial operators act
on fields mirrored to 4 Ny points (:mod:`kspace_mlx.radial`). The radial PML
is on the outer side only; with ``pml_inside=False`` the grid is enlarged by
``pml_x`` on both axial sides and ``pml_y`` on the outer radial side.

All Phase 2-3 features are available, with k-Wave's names and conventions:
``p0``; ``p`` / ``ux`` / ``uy`` sources in all modes; heterogeneous
``sound_speed``, ``density``, ``alpha_coeff``; Stokes absorption, selected by
any ``alpha_coeff`` (as in ``kspaceFirstOrderAS``); nonlinearity (``BonA``, §7); all sensor outputs
(``uy`` is the radial velocity u_r; ``u_non_staggered`` uses the periodic
half-cell shift along r, as k-Wave does).
"""

import numpy as np

from .backend import get_backend
from .filters import smooth
from .grid import KGrid
from .medium import _get
from .pml import pml_profile
from .radial import RadialOperators, mirror
from .solver2d import PML_ALPHA_DEFAULT, PML_SIZE_DEFAULT, _pair, check_inputs, time_loop

RADIAL_SYMMETRIES = ("WSWA-FFT",)


def smooth_p0_axisymmetric(p0):
    """k-Wave's ``Smooth`` for p0 in the axisymmetric code: smooth the field mirrored to
    4 Ny points along r (p symmetry), trim back to the user grid, restore max|p0|."""
    p0 = np.asarray(p0, dtype=float)
    return smooth(mirror(get_backend("numpy"), p0, "p"), restore_max=True)[:, : p0.shape[1]]


MEDIUM_FIELDS = (
    "sound_speed", "density", "alpha_coeff", "alpha_power", "alpha_mode", "alpha_filter",
    "alpha_sign", "sound_speed_ref", "BonA",
)


def _axisymmetric_medium(medium):
    """Medium fields as ``kspaceFirstOrderAS`` reads them (``kspaceFirstOrder_inputChecking.m``):
    ``alpha_coeff`` or ``alpha_power`` selects the absorbing branch, which is Stokes only;
    ``alpha_mode`` without any absorption field is ignored. ``medium`` is a dict or any object
    with k-Wave attributes, as in the 2D solver."""
    fields = {k: _get(medium, k) for k in MEDIUM_FIELDS if _get(medium, k) is not None}
    if "alpha_coeff" in fields or "alpha_power" in fields:
        mode = fields.get("alpha_mode")
        if mode is not None and mode != "stokes":
            raise ValueError(
                f"medium.alpha_mode = {mode!r} is not supported by the axisymmetric code (Stokes absorption only)"
            )
        fields["alpha_mode"] = "stokes"  # prepare_medium then requires alpha_coeff, as k-Wave does
    else:
        fields.pop("alpha_mode", None)
    return fields


def kspace_first_order_as(
    kgrid,
    medium,
    source,
    sensor,
    *,
    pml_size=PML_SIZE_DEFAULT,
    pml_alpha=PML_ALPHA_DEFAULT,
    pml_inside=True,
    smooth_p0=True,
    radial_symmetry="WSWA-FFT",
    backend="numpy",
):
    """Run an axisymmetric simulation and return the sensor data.

    Arguments and outputs as :func:`~kspace_mlx.solver2d.kspace_first_order_2d`
    (k-Wave names), with x axial and y radial (axis on the first column).
    ``radial_symmetry``: k-Wave's ``RadialSymmetry``; only ``'WSWA-FFT'`` (the
    k-Wave default) is implemented. ``pml_size`` / ``pml_alpha`` along y apply
    to the outer radial boundary only.
    """
    if radial_symmetry not in RADIAL_SYMMETRIES:
        raise NotImplementedError(f"radial_symmetry = {radial_symmetry!r}: only 'WSWA-FFT' is implemented")
    be = get_backend(backend) if isinstance(backend, str) else backend
    if kgrid.dt is None or kgrid.Nt is None:
        raise ValueError("kgrid.dt and kgrid.Nt must be set (make_time or set_time)")
    dt, Nt = kgrid.dt, kgrid.Nt

    med, p0, mask, record, source_masks = check_inputs(kgrid, _axisymmetric_medium(medium), source, sensor)
    c_ref = med.c_ref

    pml_x_size, pml_y_size = _pair(pml_size, int)
    pml_x_alpha, pml_y_alpha = _pair(pml_alpha, float)
    if pml_x_size < 0 or pml_y_size < 0:
        raise ValueError(f"pml_size must be >= 0 (got {(pml_x_size, pml_y_size)})")
    if pml_inside and (2 * pml_x_size > kgrid.Nx or pml_y_size > kgrid.Ny):
        raise ValueError(
            f"pml_size = {(pml_x_size, pml_y_size)} does not fit in a {kgrid.Nx} x {kgrid.Ny} grid with "
            "pml_inside=True (axisymmetric: 2 * pml_x < Nx and pml_y < Ny)"
        )

    if smooth_p0 and p0 is not None:
        p0 = smooth_p0_axisymmetric(p0)

    if pml_inside:
        grid, final_region = kgrid, None
    else:
        grid = KGrid(kgrid.Nx + 2 * pml_x_size, kgrid.dx, kgrid.Ny + pml_y_size, kgrid.dy)
        pad = ((pml_x_size, pml_x_size), (0, pml_y_size))
        p0 = None if p0 is None else np.pad(p0, pad)
        mask = np.pad(mask, pad)
        source_masks = {k: np.pad(m, pad) for k, m in source_masks.items()}
        med = med.extended(pml_x_size, pml_y_size, outer_y_only=True)
        final_region = (slice(pml_x_size, pml_x_size + kgrid.Nx), slice(0, kgrid.Ny))
    Nx, Ny = grid.Nx, grid.Ny

    ops = RadialOperators(be, grid, c_ref, dt)
    pml = (
        be.asarray(pml_profile(Nx, grid.dx, dt, c_ref, pml_x_size, pml_x_alpha, False)[:, None]),
        be.asarray(pml_profile(Nx, grid.dx, dt, c_ref, pml_x_size, pml_x_alpha, True)[:, None]),
        be.asarray(pml_profile(Ny, grid.dy, dt, c_ref, pml_y_size, pml_y_alpha, False, outer_only=True)[None, :]),
        be.asarray(pml_profile(Ny, grid.dy, dt, c_ref, pml_y_size, pml_y_alpha, True, outer_only=True)[None, :]),
    )
    return time_loop(be, grid, dt, Nt, med, ops, pml, source, source_masks, p0, mask, record, final_region, sensor)


__all__ = ["kspace_first_order_as", "smooth_p0_axisymmetric"]
