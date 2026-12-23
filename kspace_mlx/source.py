"""Time-varying pressure and velocity sources.

``docs/formulation.md`` §4; Treeby & Cox, J. Biomed. Opt. 15(2) 2010;
Treeby et al., JASA 131(6) 2012; k-Wave User Manual (``source.p``,
``source.ux``, source modes).

k-Wave input fields (dict keys or attributes of ``source``):

* pressure: ``p_mask`` (binary), ``p`` (one row for all masked points, or one
  row per point in the column-major order of the mask; columns = time
  steps), ``p_mode`` = ``'additive'`` (default), ``'additive-no-correction'``,
  ``'dirichlet'``;
* velocity: ``u_mask``, ``ux``, ``uy`` (same layout), ``u_mode`` (same modes).

A source with ``L`` columns acts at time steps ``t_index = 1 … L`` (1-based,
k-Wave), i.e. 0-based steps ``n < L``.

Scaling, applied once on the host in float64 (N = 2 dimensions):

* pressure, additive modes: ``p * 2 dt / (N c0 dx)`` (``dx`` along x is used
  for both directions, as in k-Wave); the result is a mass source added to
  each split density ``rho_x`` and ``rho_y``;
* pressure, dirichlet: ``p / (N c0^2)``, written into ``rho_x`` and ``rho_y``,
  so that ``p = c0^2 (rho_x + rho_y)`` equals the signal at the masked points
  (where ``alpha_coeff > 0``, the absorption term is added to it, and the
  solver warns; with ``BonA``, the nonlinear term ``c0^2 (B/2A) rho^2 / rho0``
  is added too, without a warning);
* velocity, additive modes: ``ux * 2 c0 dt / dx``, ``uy * 2 c0 dt / dy``;
  dirichlet: unscaled, written into the staggered velocity.

The ``'additive'`` modes spread the masked values with the k-space source
correction ``cos(c_ref |k| dt / 2)`` (see :func:`source_kappa`);
``'additive-no-correction'`` adds them at the masked points only.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from .sensor import mask_to_indices

MODES = ("additive", "additive-no-correction", "dirichlet")


@dataclass
class SourceTerm:
    """One source term on the computational grid (host, float64)."""

    flat_index: np.ndarray  # C-order linear indices of the masked points, MATLAB order
    signal: np.ndarray  # scaled signal, shape (1 or n_points, L)
    mode: str
    length: int


@dataclass
class Sources:
    p: SourceTerm = None
    ux: SourceTerm = None
    uy: SourceTerm = None


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _term(mask, signal, mode, factor, name, mode_name, c0):
    """``factor(c)``: scale for sound speed ``c``. In a heterogeneous medium each row
    uses c0 at its source point; a single row uses c0 at the first point of the
    mask (k-Wave 1.4.1, ``kspaceFirstOrder_scaleSourceTerms.m``)."""
    if mode not in MODES:
        raise ValueError(f"{mode_name} must be one of {MODES}, got {mode!r}")
    mask = np.asarray(mask) != 0
    ix, iy = mask_to_indices(mask)
    n_points = ix.size
    if n_points == 0:
        raise ValueError(f"the mask of source.{name} is empty")
    sig = np.atleast_2d(np.asarray(signal, dtype=float))
    if sig.shape[0] not in (1, n_points):
        raise ValueError(
            f"source.{name} must have 1 row or one row per masked point ({n_points} rows), got {sig.shape[0]} rows"
        )
    flat = (ix * mask.shape[1] + iy).astype(np.int32)
    c0 = np.asarray(c0, dtype=float)
    c_rows = c0 if c0.ndim == 0 else c0.reshape(-1)[flat[: sig.shape[0]]]
    scale = np.asarray(factor(c_rows), dtype=float)
    scale = scale if scale.ndim == 0 else scale[:, None]
    return SourceTerm(flat_index=flat, signal=sig * scale, mode=mode, length=sig.shape[1])


def prepare_source(source, kgrid, c0, dt):
    """Scale the time-varying source terms of ``source`` (k-Wave conventions).

    ``kgrid`` gives the spacings; ``c0`` is the sound speed, a scalar or a map on
    the computational grid (scaling with c0 at the source points).
    Masks must already be on the computational grid. Returns :class:`Sources`.
    """
    N = 2
    out = Sources()
    p_sig = _get(source, "p")
    ux, uy = _get(source, "ux"), _get(source, "uy")
    # Consistency of signals and masks (k-Wave 1.4.1: a signal without its mask
    # is an error; a mask without a signal is accepted silently, here with a warning).
    if p_sig is not None and _get(source, "p_mask") is None:
        raise ValueError("The field source.p_mask must be defined (source.p is given)")
    if (ux is not None or uy is not None) and _get(source, "u_mask") is None:
        raise ValueError("The field source.u_mask must be defined (source.ux / source.uy is given)")
    if p_sig is None and _get(source, "p_mask") is not None:
        warnings.warn("source.p_mask is given without source.p: no pressure source", UserWarning, stacklevel=2)
    if ux is None and uy is None and _get(source, "u_mask") is not None:
        warnings.warn("source.u_mask is given without source.ux / source.uy: no velocity source", UserWarning, stacklevel=2)
    if p_sig is not None:
        mode = _get(source, "p_mode", "additive")
        if mode == "dirichlet":
            factor = lambda c: 1 / (N * c**2)  # noqa: E731
        else:
            factor = lambda c: 2 * dt / (N * c * kgrid.dx)  # noqa: E731
        out.p = _term(_get(source, "p_mask"), p_sig, mode, factor, "p", "source.p_mode", c0)
    if ux is not None or uy is not None:
        mode = _get(source, "u_mode", "additive")
        mask = _get(source, "u_mask")
        if ux is not None:
            f = (lambda c: np.ones_like(c)) if mode == "dirichlet" else (lambda c: 2 * c * dt / kgrid.dx)
            out.ux = _term(mask, ux, mode, f, "ux", "source.u_mode", c0)
        if uy is not None:
            f = (lambda c: np.ones_like(c)) if mode == "dirichlet" else (lambda c: 2 * c * dt / kgrid.dy)
            out.uy = _term(mask, uy, mode, f, "uy", "source.u_mode", c0)
    return out


def source_kappa(kgrid, c_ref, dt):
    """k-space source correction ``cos(c_ref |k| dt / 2)`` in FFT order (Treeby et al. 2012)."""
    return np.cos(c_ref * np.fft.ifftshift(kgrid.k) * dt / 2)
