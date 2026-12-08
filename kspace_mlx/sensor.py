"""Binary sensor masks and recording of acoustic quantities.

``docs/formulation.md`` §4; Treeby & Cox, J. Biomed. Opt. 15(2) 2010;
k-Wave User Manual (sensor masks, ``sensor.record``). Sensor points are
ordered as MATLAB's ``find(sensor.mask)``, i.e. in column-major order (sorted
by y, then by x), which is k-Wave's convention for ``sensor_data``.

Recordable quantities (k-Wave names in ``sensor.record``) and outputs:

* ``'p'`` -> ``p`` (n_points, n_rec); ``'p_max'``, ``'p_min'``, ``'p_rms'`` ->
  1D arrays (n_points,) over the recorded steps;
* ``'p_max_all'``, ``'p_min_all'``, ``'p_final'`` -> fields on the user grid;
* ``'u'`` -> ``ux``, ``uy`` on the staggered grids (k-Wave ``ux_sgx``, ``uy_sgy``);
* ``'u_non_staggered'`` -> ``ux_non_staggered``, ``uy_non_staggered``: velocity
  shifted back to the pressure grid by a half-cell spectral shift along its
  own axis;
* ``'u_final'`` -> ``ux_final``, ``uy_final`` (staggered, user grid);
* ``'I'`` -> ``Ix``, ``Iy`` and ``'I_avg'`` -> ``Ix_avg``, ``Iy_avg``: the velocity
  at half time steps is moved to the pressure times by a Fourier
  interpolation of half a sample along time (``fourier_shift_time``), then
  ``I = p u``; ``I_avg`` is the time mean.

Recording starts at ``record_start_index`` (1-based, as in k-Wave; default 1):
``n_rec = Nt - record_start_index + 1`` columns, the first at time
``(record_start_index - 1) dt``. Buffers are preallocated on the backend
device and converted to numpy only by :meth:`SensorRecorder.result`.
"""

import numpy as np

from .operators import shift_half_cell

RECORDABLE = (
    "p", "p_max", "p_min", "p_rms", "p_max_all", "p_min_all", "p_final",
    "u", "u_non_staggered", "u_final", "I", "I_avg",
)


def mask_to_indices(mask):
    """Return ``(ix, iy)``, the coordinates of the mask points in column-major order."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("sensor.mask must be a 2D binary array")
    order = np.flatnonzero(mask.ravel(order="F") != 0)
    ix, iy = np.unravel_index(order, mask.shape, order="F")
    return ix, iy


def fourier_shift_time(data, shift):
    """Resample ``data`` along its last axis by ``shift`` samples (Fourier interpolation).

    ``out[..., n] = data(n + shift)`` for a band-limited signal, periodic over
    the record (k-Wave's ``fourierShift``). Done on the host in float64.
    """
    data = np.asarray(data, dtype=float)
    n = data.shape[-1]
    k = 2 * np.pi * np.fft.fftfreq(n)  # rad/sample, FFT order (Nyquist -pi for even n)
    return np.real(np.fft.ifft(np.exp(1j * k * shift) * np.fft.fft(data, axis=-1), axis=-1))


class SensorRecorder:
    """Preallocated recording of the quantities listed in ``record``.

    ``mask`` is given on the computational grid (after any PML expansion);
    ``final_region`` is a pair of slices selecting the user grid (``None``:
    the whole grid). ``grid`` (a :class:`~kspace_mlx.grid.KGrid` of the
    computational grid) is needed for the non-staggered velocity.
    """

    def __init__(self, be, mask, Nt, record=("p",), final_region=None, grid=None, record_start_index=1):
        unknown = set(record) - set(RECORDABLE)
        if unknown:
            raise ValueError(f"unsupported sensor.record entries {sorted(unknown)}; supported: {RECORDABLE}")
        self.be = be
        xp = be.xp
        self.wanted = set(record)
        self.Nt = int(Nt)
        self.start = int(record_start_index) - 1  # 0-based first recorded step
        if not 0 <= self.start < self.Nt:
            raise ValueError(f"record_start_index must be in 1..{self.Nt}")
        self.n_rec = self.Nt - self.start
        self.final_region = final_region
        ix, iy = mask_to_indices(mask)
        ny = np.asarray(mask).shape[1]
        self._flat_index = be.asarray(np.asarray(ix * ny + iy, dtype=np.int32))
        self.n_points = ix.size

        # quantities stored as time series on the device
        need_p = bool(self.wanted & {"p", "I", "I_avg"})
        need_uns = bool(self.wanted & {"u_non_staggered", "I", "I_avg"})
        shape = (self.n_points, self.n_rec)
        zeros = lambda: xp.zeros(shape, dtype=be.real_dtype)  # noqa: E731
        self._series = {}
        if need_p:
            self._series["p"] = zeros()
        if "u" in self.wanted:
            self._series["ux"], self._series["uy"] = zeros(), zeros()
        if need_uns:
            self._series["ux_non_staggered"], self._series["uy_non_staggered"] = zeros(), zeros()
            if grid is None:
                raise ValueError("grid is required to record the non-staggered velocity")
            self._shift_x = be.asarray(shift_half_cell(grid.kx_vec, grid.dx, -1)[:, None])
            self._shift_y = be.asarray(shift_half_cell(grid.ky_vec, grid.dy, -1)[None, :])
        self._acc = {}  # running statistics (device arrays)
        self._final = {}

    def _points(self, field):
        return field.reshape(-1)[self._flat_index]

    def _user(self, field):
        return field if self.final_region is None else field[self.final_region]

    def record(self, t_index, p, ux=None, uy=None):
        """Store the state of time step ``t_index`` (0-based).

        ``ux``, ``uy`` (staggered velocity) are only needed when a velocity
        quantity is recorded.
        """
        be, xp = self.be, self.be.xp
        if t_index >= self.start:
            j = t_index - self.start
            first = j == 0
            s = self._series
            if "p" in s:
                s["p"][:, j] = self._points(p)
            if "ux" in s:
                s["ux"][:, j] = self._points(ux)
                s["uy"][:, j] = self._points(uy)
            if "ux_non_staggered" in s:
                ux_ns = xp.real(be.ifft(self._shift_x * be.fft(ux, axis=0), axis=0))
                uy_ns = xp.real(be.ifft(self._shift_y * be.fft(uy, axis=1), axis=1))
                s["ux_non_staggered"][:, j] = self._points(ux_ns)
                s["uy_non_staggered"][:, j] = self._points(uy_ns)
            if self.wanted & {"p_max", "p_min", "p_rms"}:
                pp = self._points(p)
                a = self._acc
                if "p_max" in self.wanted:
                    a["p_max"] = pp if first else xp.maximum(a["p_max"], pp)
                if "p_min" in self.wanted:
                    a["p_min"] = pp if first else xp.minimum(a["p_min"], pp)
                if "p_rms" in self.wanted:
                    # Kahan (compensated) sum of p^2: float32 error stays ~eps over
                    # long records (uncompensated: 6.7e-6 at Nt = 26 000; k-Wave's
                    # running mean: ~4e-6). docs/progress/phase-2.md, decisions.
                    if first:
                        a["p_sq"], a["p_sq_c"] = pp * pp, xp.zeros_like(pp)
                    else:
                        y = pp * pp - a["p_sq_c"]
                        s = a["p_sq"] + y
                        a["p_sq_c"] = (s - a["p_sq"]) - y
                        a["p_sq"] = s
            if self.wanted & {"p_max_all", "p_min_all"}:
                pu = self._user(p)
                a = self._acc
                if "p_max_all" in self.wanted:
                    a["p_max_all"] = pu if first else xp.maximum(a["p_max_all"], pu)
                if "p_min_all" in self.wanted:
                    a["p_min_all"] = pu if first else xp.minimum(a["p_min_all"], pu)
        if t_index == self.Nt - 1:
            if "p_final" in self.wanted:
                self._final["p_final"] = self._user(p)
            if "u_final" in self.wanted:
                self._final["ux_final"] = self._user(ux)
                self._final["uy_final"] = self._user(uy)

    def buffers(self):
        """Device arrays to evaluate together with the state at each step."""
        return list(self._series.values()) + list(self._acc.values()) + list(self._final.values())

    def result(self):
        """Recorded data as numpy arrays (dict with k-Wave output names)."""
        to_np = self.be.to_numpy
        w = self.wanted
        out = {}
        s = {k: to_np(v) for k, v in self._series.items()}
        if "p" in w:
            out["p"] = s["p"]
        if "u" in w:
            out["ux"], out["uy"] = s["ux"], s["uy"]
        if "u_non_staggered" in w:
            out["ux_non_staggered"], out["uy_non_staggered"] = s["ux_non_staggered"], s["uy_non_staggered"]
        for key in ("p_max", "p_min", "p_max_all", "p_min_all"):
            if key in w:
                out[key] = to_np(self._acc[key])
        if "p_rms" in w:
            out["p_rms"] = np.sqrt(to_np(self._acc["p_sq"]) / self.n_rec)
        for key, val in self._final.items():
            out[key] = to_np(val)
        if w & {"I", "I_avg"}:
            for c in ("x", "y"):
                I = s["p"] * fourier_shift_time(s[f"u{c}_non_staggered"], 0.5)
                if "I" in w:
                    out[f"I{c}"] = I
                if "I_avg" in w:
                    out[f"I{c}_avg"] = I.mean(axis=-1)
        return out
