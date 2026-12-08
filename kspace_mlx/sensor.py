"""Binary sensor masks and recording of the pressure.

``docs/formulation.md`` §4; Treeby & Cox, J. Biomed. Opt. 15(2) 2010;
k-Wave User Manual (sensor masks). Sensor points are ordered as MATLAB's
``find(sensor.mask)``, i.e. in column-major order (sorted by y, then by x),
which is k-Wave's convention for ``sensor_data``. The recorded time series
``p`` has shape ``(n_sensor_points, Nt)``; column ``n`` is the pressure at
time ``n dt`` (column 0 = t = 0).

Buffers are preallocated on the backend device and converted to numpy only
by :meth:`SensorRecorder.result`, after the time loop.
"""

import numpy as np

RECORDABLE = ("p", "p_final")


def mask_to_indices(mask):
    """Return ``(ix, iy)``, the coordinates of the mask points in column-major order."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("sensor.mask must be a 2D binary array")
    order = np.flatnonzero(mask.ravel(order="F") != 0)
    ix, iy = np.unravel_index(order, mask.shape, order="F")
    return ix, iy


class SensorRecorder:
    """Preallocated recording of ``p`` at the mask points and of ``p_final``.

    ``mask`` is given on the computational grid (after any PML expansion);
    ``final_region`` is a pair of slices selecting the user grid for
    ``p_final`` (``None``: the whole grid).
    """

    def __init__(self, be, mask, Nt, record=("p",), final_region=None):
        unknown = set(record) - set(RECORDABLE)
        if unknown:
            raise ValueError(f"unsupported sensor.record entries {sorted(unknown)}; Phase 1 supports {RECORDABLE}")
        self.be = be
        self.record_set = tuple(record)
        self.Nt = int(Nt)
        self.final_region = final_region
        ix, iy = mask_to_indices(mask)
        ny = np.asarray(mask).shape[1]
        # linear indices of the C-order flattened field, in MATLAB order
        self._flat_index = be.asarray(np.asarray(ix * ny + iy, dtype=np.int32))
        self.n_points = ix.size
        self._p = None
        if "p" in self.record_set:
            self._p = be.xp.zeros((self.n_points, self.Nt), dtype=be.real_dtype)
        self._p_final = None

    def record(self, t_index, p):
        """Store the field ``p`` of time step ``t_index`` (0-based)."""
        if self._p is not None:
            self._p[:, t_index] = p.reshape(-1)[self._flat_index]
        if "p_final" in self.record_set and t_index == self.Nt - 1:
            self._p_final = p if self.final_region is None else p[self.final_region]

    def buffers(self):
        """Device arrays to evaluate together with the state at each step."""
        return [b for b in (self._p, self._p_final) if b is not None]

    def result(self):
        """Recorded data as numpy arrays (dict with keys from ``record``)."""
        out = {}
        if self._p is not None:
            out["p"] = self.be.to_numpy(self._p)
        if "p_final" in self.record_set:
            out["p_final"] = self.be.to_numpy(self._p_final)
        return out
