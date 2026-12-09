"""Acoustic medium: input checks, staggered density, external-PML extension, Stokes absorption.

``docs/formulation.md`` §1, §6.1; Treeby et al., JASA 131(6) 2012 (heterogeneous
k-space scheme); k-Wave User Manual (``medium`` fields). Conventions read in
k-Wave 1.4.1 and settled by tests against ``tests/reference/medium.h5``:

* ``sound_speed``, ``density``, ``alpha_coeff``: a scalar or an ``(Nx, Ny)`` array;
* ρ0 on the staggered grids: linear interpolation at x + Δx/2 (resp. y + Δy/2),
  i.e. the mean of two neighbours; the last row (resp. column), outside the
  interpolation range, keeps its original value;
* under an external PML, medium maps are extended by replicating their edge
  values (k-Wave ``expandMatrix`` with two arguments);
* absorption: only ``alpha_mode = 'stokes'`` (y = 2), p = c0² (ρ + τ ρ0 ∇·u),
  τ = −2 α0 c0, α0 = ``db2neper(alpha_coeff, 2)``; ``alpha_power`` is then
  ignored (warning if ≠ 2). Power-law absorption is Phase 7.
"""

import warnings
from dataclasses import dataclass

import numpy as np


def db2neper(alpha, y=1):
    """Convert dB/(MHz^y cm) to Np/((rad/s)^y m)."""
    return 100 * np.asarray(alpha, dtype=float) * (1e-6 / (2 * np.pi)) ** y / (20 * np.log10(np.e))


def sound_speed_ref(value, sound_speed):
    """Reference sound speed c_ref: a number, or ``'max'`` (k-Wave default), ``'min'``, ``'mean'``."""
    c = np.asarray(sound_speed, dtype=float)
    if value is None or (isinstance(value, str) and value == "max"):
        return float(c.max())
    if isinstance(value, str):
        if value == "min":
            return float(c.min())
        if value == "mean":
            return float(c.mean())
        raise ValueError(f"medium.sound_speed_ref: unknown keyword {value!r} (expected 'max', 'min' or 'mean')")
    return float(np.ravel(value)[0]) if np.size(value) == 1 else float(value)


def staggered_density(rho0, axis):
    """ρ0 at the staggered points along ``axis`` (0: x + Δx/2, 1: y + Δy/2); scalars pass through."""
    rho0 = np.asarray(rho0, dtype=float)
    if rho0.ndim == 0:
        return float(rho0)
    out = rho0.copy()
    if axis == 0:
        out[:-1, :] = 0.5 * (rho0[:-1, :] + rho0[1:, :])
    else:
        out[:, :-1] = 0.5 * (rho0[:, :-1] + rho0[:, 1:])
    return out


def extend(mat, pad_x, pad_y, outer_y_only=False):
    """Extend a medium map by ``pad_x`` / ``pad_y`` points on each side, replicating its edges.

    ``outer_y_only=True``: along y, only after the last column (radial axis of the
    axisymmetric solver, k-Wave ``expandMatrix`` with ``[pml_x, pml_x, 0, pml_y]``).
    """
    mat = np.asarray(mat, dtype=float)
    if mat.ndim == 0:
        return float(mat)
    return np.pad(mat, ((pad_x, pad_x), (0 if outer_y_only else pad_y, pad_y)), mode="edge")


@dataclass
class Medium:
    """Checked medium on the user grid (host, float64). Maps are arrays, homogeneous fields floats."""

    c0: object
    rho0: object
    alpha_coeff: object = None  # dB/(MHz^2 cm), Stokes only
    c_ref: float = None

    @property
    def tau(self):
        """Stokes coefficient τ = −2 α0 c0 [s], or None without absorption."""
        if self.alpha_coeff is None:
            return None
        return -2 * db2neper(self.alpha_coeff, 2) * np.asarray(self.c0)

    def extended(self, pad_x, pad_y, outer_y_only=False):
        """The same medium extended under an external PML (edge replication)."""
        return Medium(
            extend(self.c0, pad_x, pad_y, outer_y_only),
            extend(self.rho0, pad_x, pad_y, outer_y_only),
            None if self.alpha_coeff is None else extend(self.alpha_coeff, pad_x, pad_y, outer_y_only),
            self.c_ref,
        )


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _field(value, name, shape, positive=True):
    if value is None:
        raise ValueError(f"medium.{name} must be defined")
    arr = np.asarray(value, dtype=float)
    if arr.size == 1:
        arr = arr.reshape(())
    elif arr.shape != tuple(shape):
        raise ValueError(f"medium.{name} must be a scalar or have shape {tuple(shape)}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"medium.{name} must be finite")
    if positive and not np.all(arr > 0):
        raise ValueError(f"medium.{name} must be positive")
    if not positive and not np.all(arr >= 0):
        raise ValueError(f"medium.{name} must be non-negative")
    return float(arr) if arr.ndim == 0 else arr


def prepare_medium(medium, shape):
    """Check ``medium`` (k-Wave fields) for a user grid of ``shape``; return :class:`Medium`."""
    for name, phase in (("BonA", "Phase 7 (nonlinearity)"), ("alpha_sign", "Phase 7 (power-law absorption)")):
        if _get(medium, name) is not None:
            raise NotImplementedError(f"medium.{name} is not supported yet: planned for {phase}")
    c0 = _field(_get(medium, "sound_speed"), "sound_speed", shape)
    rho0 = _field(_get(medium, "density"), "density", shape)
    alpha = _get(medium, "alpha_coeff")
    mode = _get(medium, "alpha_mode")
    if alpha is not None or mode is not None:
        if mode != "stokes":
            raise NotImplementedError(
                "only medium.alpha_mode = 'stokes' is supported; power-law absorption is planned for Phase 7"
            )
        if alpha is None:
            raise ValueError("medium.alpha_coeff must be defined with medium.alpha_mode = 'stokes'")
        alpha = _field(alpha, "alpha_coeff", shape, positive=False)
        power = _get(medium, "alpha_power")
        if power is not None and float(np.ravel(power)[0]) != 2:
            warnings.warn(
                "medium.alpha_power is ignored with Stokes absorption (alpha_power = 2 is used), as in k-Wave",
                UserWarning,
                stacklevel=2,
            )
        if _get(medium, "alpha_filter") is not None:
            raise ValueError("medium.alpha_filter is not supported with medium.alpha_mode = 'stokes'")
    c_ref = sound_speed_ref(_get(medium, "sound_speed_ref"), c0)
    return Medium(c0, rho0, alpha, c_ref)
