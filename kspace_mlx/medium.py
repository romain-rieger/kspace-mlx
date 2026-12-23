"""Acoustic medium: input checks, staggered density, external-PML extension, absorption.

``docs/formulation.md`` §1, §6; Treeby & Cox, JASA 127(5), 2010 (power law); Treeby et al., JASA 131(6) 2012 (heterogeneous
k-space scheme); k-Wave User Manual (``medium`` fields). Conventions read in
k-Wave 1.4.1 and settled by tests against ``tests/reference/medium.h5``:

* ``sound_speed``, ``density``, ``alpha_coeff``: a scalar or an ``(Nx, Ny)`` array;
* ρ0 on the staggered grids: linear interpolation at x + Δx/2 (resp. y + Δy/2),
  i.e. the mean of two neighbours; the last row (resp. column), outside the
  interpolation range, keeps its original value;
* under an external PML, medium maps are extended by replicating their edge
  values (k-Wave ``expandMatrix`` with two arguments);
* absorption (k-Wave branch selection: ``alpha_coeff`` or ``alpha_power`` given):
  ``alpha_mode = 'stokes'`` (y = 2), p = c0² (ρ + τ ρ0 ∇·u), τ = −2 α0 c0,
  ``alpha_power`` ignored (warning if ≠ 2); otherwise power law (§6.2),
  τ = −2 α0 c0^(y−1), η = 2 α0 c0^y tan(πy/2), α0 = ``db2neper(alpha_coeff, y)``,
  with ``alpha_mode`` = 'no_absorption' (τ = 0) or 'no_dispersion' (η = 0),
  ``alpha_sign`` and ``alpha_filter`` (centred k-space filter);
* nonlinearity: ``BonA`` (scalar or map), §7.
"""

import warnings
from dataclasses import dataclass, replace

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
    alpha_coeff: object = None  # dB/(MHz^y cm); y = alpha_power
    c_ref: float = None
    alpha_power: float = 2.0
    stokes: bool = True
    alpha_mode: str = None  # power law only: None, 'no_absorption', 'no_dispersion'
    alpha_sign: tuple = (1.0, 1.0)
    alpha_filter: object = None  # centred k-space filter on the grid
    BonA: object = None  # parameter of nonlinearity B/A; None: linear equations

    @property
    def tau(self):
        """Absorption coefficient τ = −2 α0 c0^(y−1) (Stokes: y = 2), or None without absorption."""
        if self.alpha_coeff is None:
            return None
        y = 2.0 if self.stokes else self.alpha_power
        tau = -2 * db2neper(self.alpha_coeff, y) * np.asarray(self.c0) ** (y - 1)
        return tau * (0.0 if self.alpha_mode == "no_absorption" else self.alpha_sign[0])

    @property
    def eta(self):
        """Dispersion coefficient η = 2 α0 c0^y tan(πy/2) of the power law, or None (lossless, Stokes)."""
        if self.alpha_coeff is None or self.stokes:
            return None
        y = self.alpha_power
        if self.alpha_mode == "no_dispersion":
            return 0 * np.asarray(self.c0)
        eta = 2 * db2neper(self.alpha_coeff, y) * np.asarray(self.c0) ** y * np.tan(np.pi * y / 2)
        return eta * self.alpha_sign[1]

    def extended(self, pad_x, pad_y, outer_y_only=False):
        """The same medium extended under an external PML (edge replication; zeros for ``alpha_filter``)."""
        ext = lambda m: None if m is None else extend(m, pad_x, pad_y, outer_y_only)  # noqa: E731
        filt = self.alpha_filter
        if filt is not None:  # k-Wave expandMatrix(filter, size, 0)
            filt = np.pad(filt, ((pad_x, pad_x), (0 if outer_y_only else pad_y, pad_y)))
        return replace(self, c0=ext(self.c0), rho0=ext(self.rho0), alpha_coeff=ext(self.alpha_coeff),
                       alpha_filter=filt, BonA=ext(self.BonA))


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


def _absorption(medium, shape):
    """Absorption fields of :class:`Medium`, with the checks of k-Wave 1.4.1."""
    alpha, power, mode, sign, filt = (
        _get(medium, f"alpha_{k}") for k in ("coeff", "power", "mode", "sign", "filter"))
    if mode is not None and mode not in ("stokes", "no_absorption", "no_dispersion"):
        raise ValueError(f"medium.alpha_mode must be 'stokes', 'no_absorption' or 'no_dispersion', got {mode!r}")
    if alpha is None and power is None:
        if mode == "stokes":
            raise ValueError("medium.alpha_coeff must be defined with medium.alpha_mode = 'stokes'")
        if mode is not None or sign is not None or filt is not None:
            warnings.warn(
                "medium.alpha_mode / alpha_sign / alpha_filter are ignored: no absorption "
                "(alpha_coeff and alpha_power are not given), as in k-Wave",
                UserWarning,
                stacklevel=3,
            )
        return {}
    if alpha is None:
        raise ValueError("medium.alpha_coeff must be defined with medium.alpha_power")
    kw = {"alpha_coeff": _field(alpha, "alpha_coeff", shape, positive=False), "stokes": mode == "stokes"}
    if sign is not None:
        sign = np.ravel(np.asarray(sign, dtype=float))
        if sign.size != 2:
            raise ValueError("medium.alpha_sign must have two elements")
        kw["alpha_sign"] = tuple(np.sign(sign))
    if mode == "stokes":
        if power is not None and float(np.ravel(power)[0]) != 2:
            warnings.warn(
                "medium.alpha_power is ignored with Stokes absorption (alpha_power = 2 is used), as in k-Wave",
                UserWarning,
                stacklevel=3,
            )
        if filt is not None:
            raise ValueError("medium.alpha_filter is not supported with medium.alpha_mode = 'stokes'")
        return kw
    if power is None or np.size(power) != 1:
        raise ValueError("medium.alpha_power must be defined as a scalar with medium.alpha_coeff")
    y = float(np.ravel(power)[0])
    if not 0 <= y < 3:
        raise ValueError(f"medium.alpha_power must be between 0 and 3, got {y}")
    if y == 1 and mode != "no_dispersion":
        raise ValueError(
            "the dispersion term is not defined for medium.alpha_power = 1: use a value close to 1 "
            "or medium.alpha_mode = 'no_dispersion'"
        )
    if filt is not None:
        filt = np.asarray(filt, dtype=float)
        if filt.shape != tuple(shape):
            raise ValueError(f"medium.alpha_filter must have shape {tuple(shape)}, got {filt.shape}")
    kw.update(alpha_power=y, alpha_mode=mode, alpha_filter=filt)
    return kw


def prepare_medium(medium, shape):
    """Check ``medium`` (k-Wave fields) for a user grid of ``shape``; return :class:`Medium`."""
    c0 = _field(_get(medium, "sound_speed"), "sound_speed", shape)
    rho0 = _field(_get(medium, "density"), "density", shape)
    kw = _absorption(medium, shape)
    c_ref = sound_speed_ref(_get(medium, "sound_speed_ref"), c0)
    bona = _get(medium, "BonA")  # its presence selects the nonlinear equations, as in k-Wave
    if bona is not None:
        kw["BonA"] = _field(bona, "BonA", shape, positive=False)
    return Medium(c0, rho0, c_ref=c_ref, **kw)
